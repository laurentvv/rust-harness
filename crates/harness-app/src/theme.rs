use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Frame, Margin, Stroke};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use syntect::easy::HighlightLines;
use syntect::highlighting::{Style as SynStyle, ThemeSet};
use syntect::parsing::SyntaxSet;

/// Obsidian / Slate IDE color palette.
pub struct Palette;

impl Palette {
    pub const CANVAS: Color32 = Color32::from_rgb(11, 15, 20); // #0B0F14
    pub const SURFACE: Color32 = Color32::from_rgb(18, 23, 32); // #121720
    pub const CARD: Color32 = Color32::from_rgb(24, 32, 44); // #18202C
    pub const ELEVATED: Color32 = Color32::from_rgb(31, 41, 55); // #1F2937
    pub const BORDER: Color32 = Color32::from_rgb(38, 48, 66); // #263042
    pub const BORDER_ACTIVE: Color32 = Color32::from_rgb(66, 86, 118);

    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(230, 237, 243); // #E6EDF3
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(139, 148, 158); // #8B949E
    pub const TEXT_DIM: Color32 = Color32::from_rgb(96, 108, 124);

    pub const ACCENT: Color32 = Color32::from_rgb(88, 166, 255); // #58A6FF
    pub const ACCENT_SOFT: Color32 = Color32::from_rgba_premultiplied(24, 48, 78, 220);
    pub const THINKING: Color32 = Color32::from_rgb(163, 113, 247); // #A371F7
    pub const THINKING_BG: Color32 = Color32::from_rgb(24, 21, 38);

    pub const SUCCESS: Color32 = Color32::from_rgb(63, 185, 80); // #3FB950
    pub const SUCCESS_BG: Color32 = Color32::from_rgb(18, 38, 28);
    pub const WARNING: Color32 = Color32::from_rgb(210, 153, 34); // #D29922
    pub const WARNING_BG: Color32 = Color32::from_rgb(42, 33, 16);
    pub const DANGER: Color32 = Color32::from_rgb(248, 81, 73); // #F85149
    pub const DANGER_BG: Color32 = Color32::from_rgb(48, 20, 22);
}

type HighlightCacheKey = (String, String, Option<Color32>);

/// Shared `syntect` assets loaded once for code & diff highlighting.
pub struct SyntaxHighlighter {
    pub syntax_set: SyntaxSet,
    pub theme: syntect::highlighting::Theme,
    cache: Mutex<HashMap<HighlightCacheKey, egui::text::LayoutJob>>,
    /// Previous generation kept as a read-through fallback: `clear()` on a full cache made a
    /// >4 096-line diff re-highlight hundreds of lines per frame, every frame.
    cache_old: Mutex<HashMap<HighlightCacheKey, egui::text::LayoutJob>>,
}

impl Default for SyntaxHighlighter {
    fn default() -> Self {
        let syntax_set = SyntaxSet::load_defaults_newlines();
        let theme_set = ThemeSet::load_defaults();
        let theme = theme_set
            .themes
            .get("base16-ocean.dark")
            .cloned()
            .unwrap_or_else(|| theme_set.themes.values().next().expect("theme").clone());
        Self {
            syntax_set,
            theme,
            cache: Mutex::new(HashMap::new()),
            cache_old: Mutex::new(HashMap::new()),
        }
    }
}

impl SyntaxHighlighter {
    /// Highlights a single line into an `egui::text::LayoutJob` using `Cascadia Code` / Monospace,
    /// caching per `(line, ext, bg_tint)` to avoid re-lexing every frame at 60-120fps.
    pub fn highlight_line_job(
        &self,
        line: &str,
        ext: &str,
        bg_tint: Option<Color32>,
    ) -> egui::text::LayoutJob {
        let key = (line.to_owned(), ext.to_owned(), bg_tint);
        if let Ok(guard) = self.cache.lock()
            && let Some(cached) = guard.get(&key)
        {
            return cached.clone();
        }
        if let Ok(guard) = self.cache_old.lock()
            && let Some(cached) = guard.get(&key)
        {
            return cached.clone();
        }

        let mut job = egui::text::LayoutJob::default();
        let syntax = self
            .syntax_set
            .find_syntax_by_extension(ext)
            .unwrap_or_else(|| self.syntax_set.find_syntax_plain_text());
        let mut hl = HighlightLines::new(syntax, &self.theme);
        let ranges = hl
            .highlight_line(line, &self.syntax_set)
            .unwrap_or_default();
        let font_id = egui::FontId::monospace(12.5);

        if ranges.is_empty() {
            let mut fmt = egui::TextFormat::simple(font_id, Palette::TEXT_PRIMARY);
            if let Some(bg) = bg_tint {
                fmt.background = bg;
            }
            job.append(line, 0.0, fmt);
        } else {
            for (SynStyle { foreground, .. }, text) in ranges {
                let color = Color32::from_rgb(foreground.r, foreground.g, foreground.b);
                let mut fmt = egui::TextFormat::simple(font_id.clone(), color);
                if let Some(bg) = bg_tint {
                    fmt.background = bg;
                }
                job.append(text, 0.0, fmt);
            }
        }

        if let Ok(mut guard) = self.cache.lock() {
            if guard.len() >= 4_096 {
                // Rotate instead of clearing: the previous generation still answers lookups
                // while the current one refills.
                if let Ok(mut old) = self.cache_old.lock() {
                    *old = std::mem::take(&mut guard);
                }
            }
            guard.insert(key, job.clone());
        }
        job
    }
}

/// Loads Windows `Segoe UI` + `Cascadia Code` (fallback `Consolas`) + Phosphor icons.
pub fn configure_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    if let Ok(segoe) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
        fonts
            .font_data
            .insert("segoe_ui".to_owned(), Arc::new(FontData::from_owned(segoe)));
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .insert(0, "segoe_ui".to_owned());
    }

    let mono_bytes = std::fs::read(r"C:\Windows\Fonts\CascadiaCode.ttf")
        .or_else(|_| std::fs::read(r"C:\Windows\Fonts\consola.ttf"));
    if let Ok(bytes) = mono_bytes {
        fonts
            .font_data
            .insert("cascadia".to_owned(), Arc::new(FontData::from_owned(bytes)));
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .insert(0, "cascadia".to_owned());
    }

    egui_phosphor::add_to_fonts(&mut fonts, egui_phosphor::Variant::Regular);

    // Append Windows Unicode Symbol fallback AFTER Phosphor so checkmarks/arrows render cleanly.
    if let Ok(sym) = std::fs::read(r"C:\Windows\Fonts\seguisym.ttf") {
        fonts.font_data.insert(
            "segoe_symbol".to_owned(),
            Arc::new(FontData::from_owned(sym)),
        );
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .push("segoe_symbol".to_owned());
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .push("segoe_symbol".to_owned());
    }

    // Last fallback for CJK: Qwen models sometimes slip Chinese words into their answers,
    // which otherwise render as empty boxes.
    if let Ok(cjk) = std::fs::read(r"C:\Windows\Fonts\msyh.ttc") {
        fonts
            .font_data
            .insert("cjk".to_owned(), Arc::new(FontData::from_owned(cjk)));
        for family in [FontFamily::Proportional, FontFamily::Monospace] {
            fonts
                .families
                .entry(family)
                .or_default()
                .push("cjk".to_owned());
        }
    }

    ctx.set_fonts(fonts);
}

/// Applies the Obsidian / Slate visual style to `egui`.
pub fn apply_obsidian_theme(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    let mut v = egui::Visuals::dark();

    v.override_text_color = Some(Palette::TEXT_PRIMARY);
    v.panel_fill = Palette::SURFACE;
    v.window_fill = Palette::CARD;
    v.faint_bg_color = Palette::CANVAS;
    v.extreme_bg_color = Palette::CANVAS;

    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.window_stroke = Stroke::new(1.0, Palette::BORDER);

    v.widgets.noninteractive.bg_fill = Palette::SURFACE;
    v.widgets.noninteractive.weak_bg_fill = Palette::CANVAS;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Palette::BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, Palette::TEXT_MUTED);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    // `bg_fill` paints slider rails and checkbox boxes, which sit on `CARD` surfaces.
    v.widgets.inactive.bg_fill = Palette::ELEVATED;
    v.widgets.inactive.weak_bg_fill = Palette::CARD;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, Palette::BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CornerRadius::same(6);

    v.widgets.hovered.bg_fill = Palette::ELEVATED;
    v.widgets.hovered.weak_bg_fill = Palette::ELEVATED;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, Palette::BORDER_ACTIVE);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, Palette::TEXT_PRIMARY);
    v.widgets.hovered.corner_radius = CornerRadius::same(6);

    v.widgets.active.bg_fill = Palette::ACCENT_SOFT;
    v.widgets.active.weak_bg_fill = Palette::ACCENT_SOFT;
    v.widgets.active.bg_stroke = Stroke::new(1.2, Palette::ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.5, Palette::TEXT_PRIMARY);
    v.widgets.active.corner_radius = CornerRadius::same(6);

    v.selection.bg_fill = Color32::from_rgba_unmultiplied(88, 166, 255, 65);
    v.selection.stroke = Stroke::new(1.0, Palette::ACCENT);

    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.scroll.bar_width = 7.0;
    style.spacing.scroll.handle_min_length = 28.0;
    style.interaction.tooltip_delay = 0.25;

    ctx.set_global_style(style);
}

pub fn card_frame() -> Frame {
    Frame::new()
        .fill(Palette::CARD)
        .stroke(Stroke::new(1.0, Palette::BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 10))
}

pub fn pill_badge(ui: &mut egui::Ui, label: &str, fg: Color32, bg: Color32) -> egui::Response {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.gamma_multiply(0.45)))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(label).size(11.5).color(fg).strong());
        })
        .response
}
