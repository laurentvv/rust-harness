//! Input pre-processing applied to the raw events of a frame.

use eframe::egui::{Event, PointerButton, RawInput};

/// egui only feeds the keyboard to a text field that already had focus when it was drawn, and a
/// click grants focus afterwards. A slow frame (software rendering) batches the click with the
/// typing that follows, which was then silently lost, in any text field. Cut the frame before the
/// first keyboard event that follows a primary press and replay the rest on the next frame.
pub fn hold_typing_behind_click(pending: &mut Vec<Event>, input: &mut RawInput) {
    if !pending.is_empty() {
        pending.append(&mut input.events);
        std::mem::swap(pending, &mut input.events);
    }
    let Some(press) = input.events.iter().position(|event| {
        matches!(
            event,
            Event::PointerButton {
                button: PointerButton::Primary,
                pressed: true,
                ..
            }
        )
    }) else {
        return;
    };
    let typed = input.events[press..].iter().position(|event| {
        matches!(
            event,
            Event::Text(_) | Event::Paste(_) | Event::Ime(_) | Event::Key { pressed: true, .. }
        )
    });
    if let Some(offset) = typed {
        *pending = input.events.split_off(press + offset);
    }
}
