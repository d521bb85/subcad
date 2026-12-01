//! Headless `wgpu` offscreen renderer.
//! Planned for implementation in Milestone M3.

/// Returns whether the offscreen renderer is implemented.
pub fn is_implemented() -> bool {
    false
}

/// Returns the implementation status summary for this crate.
pub fn status() -> &'static str {
    "subcad-renderer: planned for M3"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_reports_planned_milestone() {
        assert!(!is_implemented());
        assert!(status().contains("M3"));
    }
}
