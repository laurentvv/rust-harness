use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use similar::TextDiff;
use strsim::normalized_levenshtein;

/// Single edit replacement instruction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditOp {
    #[serde(alias = "old_string", alias = "oldText")]
    pub old_string: String,
    #[serde(alias = "new_string", alias = "newText")]
    pub new_string: String,
}

/// Strategy that matched the target substring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchStrategy {
    Exact,
    QuoteNormalized,
    LineNumberPrefixStripped,
    EscapeNormalized,
    UnicodeEscapeNormalized,
    LineTrimmed,
    IndentationFlexible,
    BlockAnchor,
}

impl MatchStrategy {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::QuoteNormalized => "quote_normalized",
            Self::LineNumberPrefixStripped => "line_number_prefix_stripped",
            Self::EscapeNormalized => "escape_normalized",
            Self::UnicodeEscapeNormalized => "unicode_escape_normalized",
            Self::LineTrimmed => "line_trimmed",
            Self::IndentationFlexible => "indentation_flexible",
            Self::BlockAnchor => "block_anchor",
        }
    }
}

/// Result of applying one or more edits to a file's text.
#[derive(Debug, Clone)]
pub struct AppliedEdits {
    pub updated_bytes: Vec<u8>,
    pub updated_text_lf: String,
    pub strategies: Vec<MatchStrategy>,
    pub unified_diff: String,
    pub added_lines: usize,
    pub removed_lines: usize,
}

/// Strips optional UTF-8 BOM and detects dominant line ending (`\r\n` vs `\n`), returning
/// `(has_bom, uses_crlf, normalized_lf_text)`.
pub fn decode_preserve_format(bytes: &[u8]) -> Result<(bool, bool, String)> {
    let (has_bom, slice) = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        (true, &bytes[3..])
    } else {
        (false, bytes)
    };
    let text =
        std::str::from_utf8(slice).map_err(|_| anyhow::anyhow!("File is not valid UTF-8 text"))?;
    let crlf_count = text.matches("\r\n").count();
    let lf_only_count = text.matches('\n').count().saturating_sub(crlf_count);
    let uses_crlf = crlf_count > lf_only_count;
    let lf = text.replace("\r\n", "\n").replace('\r', "\n");
    Ok((has_bom, uses_crlf, lf))
}

/// Re-encodes LF text back with original BOM and CRLF/LF convention.
#[must_use]
pub fn encode_preserve_format(has_bom: bool, uses_crlf: bool, lf_text: &str) -> Vec<u8> {
    let body = if uses_crlf {
        lf_text.replace('\n', "\r\n")
    } else {
        lf_text.to_owned()
    };
    let mut out = Vec::with_capacity(body.len() + if has_bom { 3 } else { 0 });
    if has_bom {
        out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
    }
    out.extend_from_slice(body.as_bytes());
    out
}

/// Applies a batch of edits atomically against the original text, checking for overlaps and
/// restoring BOM/CRLF on output (ported from `pi` `edit-diff.ts` + `ZCode` `edit-matchers.ts`).
pub fn apply_edits_bytes(
    original_bytes: &[u8],
    edits: &[EditOp],
    replace_all: bool,
    display_path: &str,
) -> Result<AppliedEdits> {
    if edits.is_empty() {
        bail!("No edits provided");
    }
    let (has_bom, uses_crlf, original_lf) = decode_preserve_format(original_bytes)?;
    let mut planned: Vec<(usize, usize, String, MatchStrategy)> = Vec::new();
    let mut strategies = Vec::with_capacity(edits.len());

    for (idx, op) in edits.iter().enumerate() {
        let old_lf = op.old_string.replace("\r\n", "\n");
        let new_lf = op.new_string.replace("\r\n", "\n");
        if old_lf.is_empty() {
            bail!("Edit #{idx}: old_string cannot be empty");
        }
        if old_lf == new_lf {
            bail!("Edit #{idx}: old_string and new_string are identical");
        }

        if replace_all {
            let matches: Vec<(usize, usize)> = original_lf
                .match_indices(&old_lf)
                .map(|(start, m)| (start, start + m.len()))
                .collect();
            if matches.is_empty() {
                let (start, end, replacement, strat) =
                    find_cascading_match(&original_lf, &old_lf, &new_lf)
                        .map_err(|e| anyhow::anyhow!("Edit #{idx}: {e}"))?;
                strategies.push(strat);
                planned.push((start, end, replacement, strat));
            } else {
                strategies.push(MatchStrategy::Exact);
                for (start, end) in matches {
                    planned.push((start, end, new_lf.clone(), MatchStrategy::Exact));
                }
            }
        } else {
            let (start, end, replacement, strat) =
                find_cascading_match(&original_lf, &old_lf, &new_lf)
                    .map_err(|e| anyhow::anyhow!("Edit #{idx}: {e}"))?;
            strategies.push(strat);
            planned.push((start, end, replacement, strat));
        }
    }

    // Sort and detect overlaps before mutating.
    planned.sort_by_key(|(s, e, _, _)| (*s, *e));
    for w in planned.windows(2) {
        if w[0].1 > w[1].0 {
            bail!("Overlapping edit ranges detected in batch");
        }
    }

    // Apply in reverse order so earlier byte offsets stay valid.
    let mut updated_lf = original_lf.clone();
    for (start, end, replacement, _) in planned.into_iter().rev() {
        updated_lf.replace_range(start..end, &replacement);
    }

    let (unified_diff, added_lines, removed_lines) =
        build_unified_diff(&original_lf, &updated_lf, display_path);
    let updated_bytes = encode_preserve_format(has_bom, uses_crlf, &updated_lf);

    Ok(AppliedEdits {
        updated_bytes,
        updated_text_lf: updated_lf,
        strategies,
        unified_diff,
        added_lines,
        removed_lines,
    })
}

/// Computes a unified diff and `(added_lines, removed_lines)` counts using `similar`.
#[must_use]
pub fn build_unified_diff(
    old_lf: &str,
    new_lf: &str,
    display_path: &str,
) -> (String, usize, usize) {
    let diff = TextDiff::from_lines(old_lf, new_lf);
    let mut added = 0usize;
    let mut removed = 0usize;
    for change in diff.iter_all_changes() {
        match change.tag() {
            similar::ChangeTag::Insert => added += 1,
            similar::ChangeTag::Delete => removed += 1,
            similar::ChangeTag::Equal => {}
        }
    }
    let header_old = format!("a/{display_path}");
    let header_new = format!("b/{display_path}");
    let unified = diff
        .unified_diff()
        .context_radius(4)
        .header(&header_old, &header_new)
        .to_string();
    (unified, added, removed)
}

/// 8-stage cascading matcher (ported from ZCode `edit-matchers.ts`):
/// 1. `Exact`
/// 2. `QuoteNormalized` (smart quotes + style preservation)
/// 3. `LineNumberPrefixStripped` (`12: ` / `12\t` copied from `read_file`)
/// 4. `EscapeNormalized` (`\n`, `\t`, `\"`, `\\`)
/// 5. `UnicodeEscapeNormalized` (`\uXXXX`)
/// 6. `IndentationFlexible` (common minimum indent stripped for >=2 lines)
/// 7. `LineTrimmed`
/// 8. `BlockAnchor` (first & last line trimmed match + Levenshtein middle >= 0.8 for >=3 lines)
pub fn find_cascading_match(
    content: &str,
    old_str: &str,
    new_str: &str,
) -> Result<(usize, usize, String, MatchStrategy)> {
    // 1. Exact
    if let Some((s, e)) = find_unique_substring(content, old_str)? {
        return Ok((s, e, new_str.to_owned(), MatchStrategy::Exact));
    }

    // 2. Quote normalized (curly quotes / NBSP -> straight ASCII quotes/spaces with byte-offset mapping)
    let (norm_content, byte_map) = normalize_quotes_with_map(content);
    let norm_old = normalize_quotes(old_str);
    if norm_content != content
        && let Some((ns, ne)) = find_unique_substring(&norm_content, &norm_old)?
    {
        let orig_s = byte_map[ns];
        let orig_e = byte_map[ne];
        let matched_slice = &content[orig_s..orig_e];
        let adjusted_new = preserve_quote_style(matched_slice, new_str);
        return Ok((orig_s, orig_e, adjusted_new, MatchStrategy::QuoteNormalized));
    }

    // 3. Strip line-number prefixes copied from `read_file` (`  42: code` or `42\tcode`)
    if let Some(stripped_old) = strip_line_number_prefixes(old_str)
        && stripped_old != old_str
        && let Some((s, e)) = find_unique_substring(content, &stripped_old)?
    {
        let stripped_new =
            strip_line_number_prefixes(new_str).unwrap_or_else(|| new_str.to_owned());
        return Ok((s, e, stripped_new, MatchStrategy::LineNumberPrefixStripped));
    }

    // 4. Escape normalized (`\n`, `\t`, etc.)
    let unescaped_old = unescape_basic(old_str);
    if unescaped_old != old_str
        && let Some((s, e)) = find_unique_substring(content, &unescaped_old)?
    {
        let unescaped_new = unescape_basic(new_str);
        return Ok((s, e, unescaped_new, MatchStrategy::EscapeNormalized));
    }

    // 5. Unicode escape normalized (`\u003c` -> `<`)
    let uni_old = unescape_unicode(old_str);
    if uni_old != old_str
        && let Some((s, e)) = find_unique_substring(content, &uni_old)?
    {
        let uni_new = unescape_unicode(new_str);
        return Ok((s, e, uni_new, MatchStrategy::UnicodeEscapeNormalized));
    }

    let line_spans = compute_line_spans(content);
    let content_lines: Vec<&str> = line_spans.iter().map(|&(s, e)| &content[s..e]).collect();
    let old_lines: Vec<&str> = old_str.split('\n').collect();

    // 6. Indentation flexible (>= 2 lines, preserves relative indent & reindents replacement)
    if old_lines.len() >= 2
        && let Some((start_line, end_line)) =
            match_indentation_flexible(&content_lines, &old_lines)?
    {
        return Ok(replaced_block(
            &content_lines,
            &line_spans,
            start_line,
            end_line,
            new_str,
            MatchStrategy::IndentationFlexible,
        ));
    }

    // 7. Line trimmed
    if let Some((start_line, end_line)) = match_lines_trimmed(&content_lines, &old_lines)? {
        return Ok(replaced_block(
            &content_lines,
            &line_spans,
            start_line,
            end_line,
            new_str,
            MatchStrategy::LineTrimmed,
        ));
    }

    // 8. Block anchor (>= 3 lines: exact trimmed first & last line + avg Levenshtein >= 0.8)
    if old_lines.len() >= 3
        && let Some((start_line, end_line)) = match_block_anchor(&content_lines, &old_lines)?
    {
        return Ok(replaced_block(
            &content_lines,
            &line_spans,
            start_line,
            end_line,
            new_str,
            MatchStrategy::BlockAnchor,
        ));
    }

    bail!("old_string did not match anywhere in file (tried all 8 matching strategies)")
}

fn find_unique_substring(haystack: &str, needle: &str) -> Result<Option<(usize, usize)>> {
    if needle.is_empty() {
        return Ok(None);
    }
    let mut matches = haystack.match_indices(needle);
    let Some((first_idx, matched)) = matches.next() else {
        return Ok(None);
    };
    if matches.next().is_some() {
        bail!("old_string matched multiple locations; include more surrounding context lines");
    }
    Ok(Some((first_idx, first_idx + matched.len())))
}

fn normalize_quotes_with_map(s: &str) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(s.len());
    let mut map = Vec::with_capacity(s.len() + 1);
    for (orig_idx, c) in s.char_indices() {
        let mapped = match c {
            '\u{201C}' | '\u{201D}' => '"',
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{00A0}' => ' ',
            other => other,
        };
        let mut buf = [0u8; 4];
        let encoded = mapped.encode_utf8(&mut buf);
        for _ in encoded.as_bytes() {
            map.push(orig_idx);
        }
        out.push_str(encoded);
    }
    map.push(s.len());
    (out, map)
}

fn normalize_quotes(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\u{201C}' | '\u{201D}' => '"',
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{00A0}' => ' ',
            other => other,
        })
        .collect()
}

fn preserve_quote_style(matched_original: &str, replacement: &str) -> String {
    let uses_curly_double =
        matched_original.contains('\u{201C}') || matched_original.contains('\u{201D}');
    if !uses_curly_double {
        return replacement.to_owned();
    }
    let mut out = String::with_capacity(replacement.len());
    let mut open = true;
    for c in replacement.chars() {
        if c == '"' {
            out.push(if open { '\u{201C}' } else { '\u{201D}' });
            open = !open;
        } else {
            out.push(c);
        }
    }
    out
}

fn strip_line_number_prefixes(s: &str) -> Option<String> {
    let lines: Vec<&str> = s.split('\n').collect();
    if lines.is_empty() {
        return None;
    }
    let mut any_stripped = false;
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        let trimmed_start = line.trim_start();
        let digits_len = trimmed_start
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if digits_len > 0 {
            let after_digits = &trimmed_start[digits_len..];
            if let Some(rest) = after_digits.strip_prefix(": ") {
                any_stripped = true;
                out.push(rest);
                continue;
            }
            if let Some(rest) = after_digits.strip_prefix(" | ") {
                any_stripped = true;
                out.push(rest);
                continue;
            }
            if let Some(rest) = after_digits.strip_prefix('\t') {
                any_stripped = true;
                out.push(rest);
                continue;
            }
        }
        out.push(line);
    }
    any_stripped.then(|| out.join("\n"))
}

fn unescape_basic(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.peek().copied() {
                Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('t') => {
                    chars.next();
                    out.push('\t');
                }
                Some('r') => {
                    chars.next();
                    // The file text is LF-normalized, where a lone CR became `\n`. A `\r\n`
                    // escape pair must still collapse into one newline, emitted by the `\n`.
                    let mut pair = chars.clone();
                    if pair.next() != Some('\\') || pair.next() != Some('n') {
                        out.push('\n');
                    }
                }
                Some('"') => {
                    chars.next();
                    out.push('"');
                }
                Some('\\') => {
                    chars.next();
                    out.push('\\');
                }
                _ => out.push(c),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn unescape_unicode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 6 <= bytes.len()
            && bytes[i] == b'\\'
            && bytes[i + 1] == b'u'
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 2..i + 6])
            && let Ok(code) = u32::from_str_radix(hex, 16)
            && let Some(ch) = char::from_u32(code)
        {
            out.push(ch);
            i += 6;
            continue;
        }
        let ch = s[i..].chars().next().expect("valid char");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn compute_line_spans(content: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    for (idx, b) in content.bytes().enumerate() {
        if b == b'\n' {
            spans.push((start, idx));
            start = idx + 1;
        }
    }
    spans.push((start, content.len()));
    spans
}

fn match_lines_trimmed(
    content_lines: &[&str],
    old_lines: &[&str],
) -> Result<Option<(usize, usize)>> {
    let n = old_lines.len();
    if n == 0 || content_lines.len() < n {
        return Ok(None);
    }
    let mut found: Option<(usize, usize)> = None;
    for start in 0..=content_lines.len() - n {
        if (0..n).all(|k| content_lines[start + k].trim() == old_lines[k].trim()) {
            if found.is_some() {
                bail!("old_string matched multiple locations under line-trimmed matching");
            }
            found = Some((start, start + n));
        }
    }
    Ok(found)
}

fn match_indentation_flexible(
    content_lines: &[&str],
    old_lines: &[&str],
) -> Result<Option<(usize, usize)>> {
    let n = old_lines.len();
    if n < 2 || content_lines.len() < n {
        return Ok(None);
    }
    let old_norm = strip_common_indent(old_lines);
    let mut found: Option<(usize, usize)> = None;
    for start in 0..=content_lines.len() - n {
        if content_lines[start].trim() != old_lines[0].trim() {
            continue;
        }
        let slice = &content_lines[start..start + n];
        if strip_common_indent(slice) == old_norm {
            if found.is_some() {
                bail!("old_string matched multiple locations under flexible indentation");
            }
            found = Some((start, start + n));
        }
    }
    Ok(found)
}

/// Replaces lines `[start_line, end_line)` with `new_str`, re-indented to the block's own base
/// indentation. These strategies match precisely because the model's indentation is off, so the
/// replacement must not carry that indentation over (rustfmt repairs `.rs` files; nothing
/// repairs Python or YAML).
fn replaced_block(
    content_lines: &[&str],
    line_spans: &[(usize, usize)],
    start_line: usize,
    end_line: usize,
    new_str: &str,
    strategy: MatchStrategy,
) -> (usize, usize, String, MatchStrategy) {
    let base_indent = slice_base_indent(&content_lines[start_line..end_line]);
    (
        line_spans[start_line].0,
        line_spans[end_line - 1].1,
        reindent_block(new_str, &base_indent),
        strategy,
    )
}

/// Shortest leading whitespace among the non-empty lines of a block.
fn slice_base_indent(lines: &[&str]) -> String {
    lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| leading_ws(l))
        .min_by_key(|ws| ws.len())
        .unwrap_or("")
        .to_owned()
}

fn strip_common_indent(lines: &[&str]) -> Vec<String> {
    let min_indent = lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| leading_ws(l).len())
        .min()
        .unwrap_or(0);
    lines
        .iter()
        .map(|l| {
            if l.trim().is_empty() {
                String::new()
            } else {
                l[min_indent.min(l.len())..].trim_end().to_owned()
            }
        })
        .collect()
}

fn reindent_block(new_str: &str, target_base_indent: &str) -> String {
    let lines: Vec<&str> = new_str.split('\n').collect();
    let norm = strip_common_indent(&lines);
    norm.into_iter()
        .map(|l| {
            if l.is_empty() {
                l
            } else {
                format!("{target_base_indent}{l}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn leading_ws(s: &str) -> &str {
    let idx = s.find(|c: char| c != ' ' && c != '\t').unwrap_or(s.len());
    &s[..idx]
}

fn match_block_anchor(
    content_lines: &[&str],
    old_lines: &[&str],
) -> Result<Option<(usize, usize)>> {
    let n = old_lines.len();
    if n < 3 || content_lines.len() < n {
        return Ok(None);
    }
    let first_old = old_lines[0].trim();
    let last_old = old_lines[n - 1].trim();
    if first_old.is_empty() || last_old.is_empty() {
        return Ok(None);
    }

    let mut found: Option<(usize, usize)> = None;
    for start in 0..=content_lines.len() - n {
        if content_lines[start].trim() != first_old
            || content_lines[start + n - 1].trim() != last_old
        {
            continue;
        }
        let middle_count = n - 2;
        let sim_sum: f64 = (1..n - 1)
            .map(|k| normalized_levenshtein(content_lines[start + k].trim(), old_lines[k].trim()))
            .sum();
        let avg_sim = sim_sum / middle_count as f64;
        if avg_sim >= 0.8 {
            if found.is_some() {
                bail!("old_string matched multiple block-anchor locations");
            }
            found = Some((start, start + n));
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_bom_and_crlf() {
        let mut orig = vec![0xEF, 0xBB, 0xBF];
        orig.extend_from_slice(b"fn main() {\r\n    let x = 1;\r\n}\r\n");
        let applied = apply_edits_bytes(
            &orig,
            &[EditOp {
                old_string: "let x = 1;".to_owned(),
                new_string: "let x = 2;".to_owned(),
            }],
            false,
            "src/main.rs",
        )
        .expect("apply");
        assert!(applied.updated_bytes.starts_with(&[0xEF, 0xBB, 0xBF]));
        let text = std::str::from_utf8(&applied.updated_bytes[3..]).unwrap();
        assert!(text.contains("let x = 2;\r\n"));
        assert_eq!(applied.strategies, vec![MatchStrategy::Exact]);
    }

    #[test]
    fn quote_normalized_matches_curly_quotes() {
        let content = "let msg = \u{201C}hello\u{201D};\n";
        let (s, e, repl, strat) =
            find_cascading_match(content, "let msg = \"hello\";", "let msg = \"world\";")
                .expect("should match curly quotes");
        assert_eq!(strat, MatchStrategy::QuoteNormalized);
        assert_eq!(&content[s..e], "let msg = \u{201C}hello\u{201D};");
        assert_eq!(repl, "let msg = \u{201C}world\u{201D};");
    }

    #[test]
    fn tests_cascading_matchers() {
        let content = "fn demo() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n}\n";

        // Line-number prefix stripped
        let (_, _, _, s3) =
            find_cascading_match(content, "  2:     let a = 1;", "    let a = 10;").unwrap();
        assert_eq!(s3, MatchStrategy::LineNumberPrefixStripped);

        // Indentation flexible
        let (_, _, repl7, s7) =
            find_cascading_match(content, "let a = 1;\nlet b = 2;", "let a = 9;\nlet b = 8;")
                .unwrap();
        assert_eq!(s7, MatchStrategy::IndentationFlexible);
        assert!(repl7.starts_with("    let a = 9;"));

        // Block anchor
        let (_, _, _, s8) = find_cascading_match(
            content,
            "fn demo() {\n    let a = 1;\n    let b = 20;\n    let c = 3;\n}",
            "fn demo() {\n    let a = 99;\n}",
        )
        .unwrap();
        assert_eq!(s8, MatchStrategy::BlockAnchor);
    }

    #[test]
    fn fuzzy_line_matches_keep_the_block_indentation() {
        // Classic off-by-one-base edit: the model kept the block's relative indentation but
        // shifted everything 4 columns left. Only the flexible/trimmed strategies can match,
        // and the replacement must be re-indented to the block's own base instead of being
        // inserted with the model's flat indentation.
        let content = "fn f() {\n    if ready {\n        step_one();\n    }\n}\n";
        let (s, e, repl, strat) = find_cascading_match(
            content,
            "if ready {\n    step_one();\n}",
            "if ready {\n    step_two();\n}",
        )
        .unwrap();
        assert_eq!(strat, MatchStrategy::IndentationFlexible);
        assert_eq!(&content[..s], "fn f() {\n");
        assert_eq!(&content[e..], "\n}\n");
        assert_eq!(repl, "    if ready {\n        step_two();\n    }");

        // Fully flat replacement (no relative indentation at all): at minimum the block's base
        // must be applied instead of the model's column 0.
        let (_, _, flat, strat) = find_cascading_match(
            content,
            "if ready {\nstep_one();\n}",
            "if ready {\nstep_two();\n}",
        )
        .unwrap();
        assert_eq!(strat, MatchStrategy::LineTrimmed);
        assert!(flat.starts_with("    if ready {"), "{flat:?}");
    }

    #[test]
    fn escape_normalization_maps_a_lone_cr_to_a_newline() {
        let content = "alpha\nbeta\n";
        let (s, e, repl, strat) =
            find_cascading_match(content, r"alpha\rbeta", r"alpha\rgamma").unwrap();
        assert_eq!(strat, MatchStrategy::EscapeNormalized);
        assert_eq!(&content[s..e], "alpha\nbeta");
        assert_eq!(repl, "alpha\ngamma");

        // A `\r\n` escape pair stays a single newline.
        let (_, _, repl, _) =
            find_cascading_match(content, r"alpha\r\nbeta", r"alpha\r\ngamma").unwrap();
        assert_eq!(repl, "alpha\ngamma");
    }
}
