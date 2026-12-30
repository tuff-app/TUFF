import Foundation

/// Controlled layer residency. The bounded path keeps global tables and the
/// given layers resident, and streams the others.
public enum DenseResidencyPolicy: Sendable, Equatable, Codable {
    case automatic(weightBudgetBytes: UInt64)
    case resident
    case bounded(residentLayers: Set<Int>)

    /// A dense model reads one streamed layer while it computes another, and
    /// wires the layers it keeps. `TUFF_DENSE_READAHEAD=off` reads them one
    /// after another into pageable memory and has Auto keep none, as before 15.1.
    public static let readsAhead = ProcessInfo.processInfo.environment["TUFF_DENSE_READAHEAD"] != "off"
}
