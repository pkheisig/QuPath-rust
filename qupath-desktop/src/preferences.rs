// SPDX-License-Identifier: GPL-3.0-or-later
use crate::api::ApiResponse;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fs, path::Path};

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Preferences {
    overview: bool,
    location: bool,
    scalebar: bool,
    brush_radius: u16,
    fill_alpha: f32,
}

impl Preferences {
    fn parse(body: &[u8]) -> Option<Self> {
        let p: Self = serde_json::from_slice(body).ok()?;
        ((1..=512).contains(&p.brush_radius) && (0.0..=1.0).contains(&p.fill_alpha)).then_some(p)
    }
}

pub fn handle(dir: &Path, body: Option<&[u8]>) -> ApiResponse {
    let path = dir.join("viewer-preferences.json");
    let Some(body) = body else {
        return match fs::read(&path) {
            Ok(data) => ApiResponse::ok_json(&json!(Preferences::parse(&data))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                ApiResponse::ok_json(&json!(null))
            }
            Err(e) => ApiResponse::err_json("500 Internal Server Error", e.to_string()),
        };
    };
    let Some(p) = Preferences::parse(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid viewer preferences");
    };
    match crate::sidecar::replace(&path, json!(p).to_string().as_bytes()) {
        Ok(()) => ApiResponse::ok_json(&json!(p)),
        Err(e) => ApiResponse::err_json("500 Internal Server Error", e.to_string()),
    }
}

#[test]
fn validate_preferences() {
    let mut p =
        json!({"overview":true,"location":true,"scalebar":false,"brushRadius":14,"fillAlpha":0.35});
    assert!(Preferences::parse(p.to_string().as_bytes()).is_some());
    p["brushRadius"] = json!(0);
    assert!(Preferences::parse(p.to_string().as_bytes()).is_none());
    p["brushRadius"] = json!(10);
    p["fillAlpha"] = json!(1.5);
    assert!(Preferences::parse(p.to_string().as_bytes()).is_none());
}
