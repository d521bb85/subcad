//! OS-level execution sandbox (Seatbelt, Landlock/namespaces, Job Objects).
//! Planned for implementation in Milestone M2.

/// Returns whether the OS execution sandbox is implemented.
pub fn is_implemented() -> bool {
    false
}

/// Returns the implementation status summary for this crate.
pub fn status() -> &'static str {
    "subcad-sandbox: planned for M2"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_reports_planned_milestone() {
        assert!(!is_implemented());
        assert!(status().contains("M2"));
    }
}
