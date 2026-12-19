import TUFFModelCatalog

/// The single answer to "does this checkpoint offer Low/Medium/High thinking".
/// The settings UI and the request validator ask by family and manifest id;
/// the tokenizer asks whether the chat template itself renders the effort
/// marker. All three rules live here so a new level-aware model is one edit.
public enum EffortLevelSupport {
    /// The chat-template line only Bonsai 2.5, Qwen 3.8 27B and the Qwen 4
    /// templates carry.
    public static let xhighEffortMarker = "reasoning_effort|default('xhigh')"

    public static func supportsTemplate(_ chatTemplate: String?) -> Bool {
        chatTemplate?.contains(xhighEffortMarker) ?? false
    }
    /// Checkpoints whose family alone does not imply effort levels, but whose
    /// chat template carries Bonsai 2.5's effort marker.
    public static let bonsai25ManifestModelID = "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit"
    public static let qwen38_27BManifestModelID = "mlx-community/Qwen3.8-27B-4bit"

    public static let manifestModelIDs: Set<String> = [
        bonsai25ManifestModelID,
        qwen38_27BManifestModelID,
    ]

    public static func supports(family: ModelFamily, manifestModelID: String?) -> Bool {
        if family == .qwen4Exp || family == .inkling2 { return true }
        guard family == .qwen36, let manifestModelID else { return false }
        return manifestModelIDs.contains(manifestModelID)
    }

    public static func supports(modelID: TUFFModelID) -> Bool {
        guard let descriptor = TUFFModelCatalog.all.first(where: { $0.id == modelID }),
              let family = ModelFamily(rawValue: descriptor.family.rawValue) else { return false }
        return supports(family: family, manifestModelID: descriptor.source.manifestModelID)
    }
}
