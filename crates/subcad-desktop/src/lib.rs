//! Tauri v2 + Three.js desktop inspection viewer shell.
//! Planned for implementation in Milestone M5.

/// Returns whether the desktop viewer is implemented.
pub fn is_implemented() -> bool {
    false
}

/// Returns the implementation status summary for this crate.
pub fn status() -> &'static str {
    "subcad-desktop: planned for M5"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_reports_planned_milestone() {
        assert!(!is_implemented());
        assert!(status().contains("M5"));
    }
}
