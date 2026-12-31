import Foundation
import TUFFInferenceTypes

/// Shared text conversation mapping for the app's Apple adapter, CLI and API.
public enum AppleTextRequest {
    public static func make(messages: [InferenceChatMessage], maxNewTokens: Int,
                            temperature: Float) throws -> AppGenerationRequest {
        func invalid(_ message: String) -> AppInferenceError { .invalidRequest(message) }
        guard maxNewTokens > 0, temperature.isFinite, (0...2).contains(temperature) else {
            throw invalid("Apple requires a positive output limit and temperature between 0 and 2.")
        }
        var instructions: [String] = [], history: [AppChatTurn] = []
        // User messages in a row are one message, as with every other model.
        var pending: [String] = []
        func joined() -> String { pending.filter { !$0.isEmpty }.joined(separator: "\n\n") }
        for message in messages {
            guard message.toolCalls.isEmpty, message.toolCallID == nil,
                  message.thinking?.isEmpty ?? true else {
                throw invalid("Apple supports text conversations without tools or reasoning history.")
            }
            let text = message.content ?? ""
            switch message.role {
            case .system, .developer:
                guard history.isEmpty, pending.isEmpty else {
                    throw invalid("System instructions must precede the conversation.")
                }
                instructions.append(text)
            case .user:
                pending.append(text)
            case .assistant:
                guard !pending.isEmpty else { throw invalid("An assistant reply needs a preceding user message.") }
                history.append(AppChatTurn(prompt: joined(), response: text))
                pending = []
            case .tool:
                throw invalid("Apple tool messages are unsupported.")
            }
        }
        guard !pending.isEmpty else { throw invalid("Apple conversations must end with a user message.") }
        return AppGenerationRequest(modelDirectory: URL(fileURLWithPath: "/"), prompt: joined(),
            systemPrompt: instructions.joined(separator: "\n\n"), history: history,
            maxNewTokens: maxNewTokens, temperature: temperature, topK: nil, topP: nil)
    }
}
