//! Immutable `.cad/snapshots/` manager.
//! Planned for implementation in Milestone M3.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotMeta {
    pub id: String,
    pub created_at: String,
}

pub fn status() -> &'static str {
    "snapshot: planned for M3"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_status_mentions_m3() {
        assert!(status().contains("M3"));
    }
}
