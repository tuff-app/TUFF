/// Controlled layer residency. The bounded path keeps global tables and the
/// given layers resident, and reads each other layer while an earlier one is
/// computed.
public enum DenseResidencyPolicy: Sendable, Equatable, Codable {
    case automatic(weightBudgetBytes: UInt64)
    case resident
    case bounded(residentLayers: Set<Int>)

    /// `count` of a model's layers to keep in memory, spread evenly, so each
    /// streamed layer is read while the ones between are computed.
    public static func spreadLayers(_ count: Int, of total: Int) -> Set<Int> {
        let kept = min(count, total)
        guard kept > 0 else { return [] }
        return Set((0..<kept).map { $0 * total / kept })
    }
}
