use serde_json::{Map, Value};

/// Sanitizes a JSON Schema object for strict `llama.cpp` Jinja tool templates.
///
/// Mirrors OpenFox's `schema-sanitizer`: removes `$schema`, `additionalProperties`,
/// `null` entries, converts `const` into single-item `enum`, fills empty `items: {}`,
/// and ensures object schemas always expose a `properties` object.
#[must_use]
pub fn sanitize_schema(value: &Value) -> Value {
    sanitize_node(value)
}

fn sanitize_node(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if v.is_null() || k == "$schema" || k == "additionalProperties" {
                    continue;
                }
                if k == "const" {
                    out.insert("enum".to_owned(), Value::Array(vec![v.clone()]));
                    continue;
                }
                if k == "items" && matches!(v, Value::Object(m) if m.is_empty()) {
                    let mut fallback = Map::new();
                    fallback.insert("type".to_owned(), Value::String("string".to_owned()));
                    out.insert(k.clone(), Value::Object(fallback));
                    continue;
                }
                out.insert(k.clone(), sanitize_node(v));
            }
            let is_object_type = out
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| t == "object");
            if is_object_type && !out.contains_key("properties") {
                out.insert("properties".to_owned(), Value::Object(Map::new()));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sanitize_node).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sanitizes_strict_template_quirks() {
        let raw = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "tags": { "type": "array", "items": {} },
                "mode": { "const": "fast" },
                "meta": { "type": "object" },
                "nullable": null
            }
        });
        let clean = sanitize_schema(&raw);
        assert!(clean.get("$schema").is_none());
        assert!(clean.get("additionalProperties").is_none());
        assert_eq!(clean["properties"]["tags"]["items"]["type"], "string");
        assert_eq!(clean["properties"]["mode"]["enum"], json!(["fast"]));
        assert!(clean["properties"]["meta"]["properties"].is_object());
        assert!(clean["properties"].get("nullable").is_none());
    }
}
