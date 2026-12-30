import Foundation

/// Automatic context targets scale with both this model's KV cost and the
/// Mac's memory. Runtime observations refine cache and chunk choices.
public enum AppAutomaticMemoryProfile: String, Codable, CaseIterable,
                                       Identifiable, Sendable {
    case speed
    case balanced
    case context

    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .speed: "Speed"
        case .balanced: "Balanced"
        case .context: "Context"
        }
    }

    public var explanation: String {
        switch self {
        case .speed:
            "Prioritizes decode speed and a lighter context. A dense model too big for memory keeps as many layers in memory as fit. Repeated local observations refine cache choices."
        case .balanced:
            "Balances response latency, memory and context. A dense model too big for memory keeps as many layers in memory as fit. Larger caches are used when observations support them."
        case .context:
            "Uses the longest context that fits. A dense model too big for memory keeps no layers in memory: short chats use much less memory, and replies are slower. The calculated allocation is for a full chat."
        }
    }

    // Compatibility planner for callers without a verified weight layout.
    var contextCapacityDivisor: Int {
        switch self { case .speed: 4; case .balanced: 2; case .context: 1 }
    }

}
