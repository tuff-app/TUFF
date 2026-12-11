import Foundation

/// The per-worker staging bound. Writers keep each scratch buffer under it —
/// the M1a copy budget caps per-worker staging well under 1 MB.
public enum BoundedScratch {
    public static let defaultLimitBytes: Int = 1_048_576 - 1  // strictly under 1 MB
}
