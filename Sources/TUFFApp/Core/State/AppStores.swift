import Foundation
import Observation
import TUFFInferenceTypes
import TUFFRuntimeDescriptions
import TUFFModelMetadata
import TUFFModelCatalog

public enum AppRunState: Equatable, Sendable {
    case idle
    case running
}

/// Chat drafts, transcript state, and attachment ownership. Persistence is
/// layered onto this store so the UI does not have to know where chats live.
@MainActor
@Observable
public final class AppConversationStore {
    private struct DraftState {
        var promptText = ""
        var images: [AppImageAttachment] = []
        var documents: [AppDocumentAttachment] = []
        var imageError: String?
        var documentNotice: String?
        var addingImagesCount = 0
        var isEmpty: Bool {
            promptText.isEmpty && images.isEmpty && documents.isEmpty
                && imageError == nil && documentNotice == nil
        }
    }
    private var draftByConversation: [UUID: DraftState] = [:]
    private var unscopedDraft = DraftState()
    private var draftState: DraftState {
        get {
            if let selectedConversationID {
                return draftByConversation[selectedConversationID] ?? DraftState()
            }
            return unscopedDraft
        }
        set {
            if let selectedConversationID { draftByConversation[selectedConversationID] = newValue }
            else { unscopedDraft = newValue }
        }
    }
    public var promptText: String {
        get { draftState.promptText }
        set { var state = draftState; state.promptText = newValue; draftState = state }
    }
    public var imageAttachments: [AppImageAttachment] {
        get { draftState.images }
        set { var state = draftState; state.images = newValue; draftState = state }
    }
    public var documentAttachments: [AppDocumentAttachment] {
        get { draftState.documents }
        set { var state = draftState; state.documents = newValue; draftState = state }
    }
    public var imageAttachmentError: String? {
        get { draftState.imageError }
        set { var state = draftState; state.imageError = newValue; draftState = state }
    }
    public var documentAttachmentNotice: String? {
        get { draftState.documentNotice }
        set { var state = draftState; state.documentNotice = newValue; draftState = state }
    }
    var addingImagesCount: Int {
        get { draftState.addingImagesCount }
        set { var state = draftState; state.addingImagesCount = newValue; draftState = state }
    }
    private struct OutputState {
        var promptText = ""
        var assistantPrefix = ""
        var images: [AppImageAttachment] = []
        var documents: [AppDocumentAttachment] = []
        var text = ""
        var thinking = ""
        var toolActivities: [AppToolActivity] = []
        var finishedToolActivityCount = 0
        var toolRounds: [AppToolRound] = []
        var sources: [AppSource] = []
        var capabilities: AppChatCapabilities = .none
        var turnIsRecorded = false
    }

    private var outputByConversation: [UUID: OutputState] = [:]
    private var unscopedOutput = OutputState()
    private var outputWriteTargetID: UUID?
    private var sessionIDs: [UUID: UUID] = [:]

    private var outputState: OutputState {
        get {
            if let id = outputWriteTargetID ?? selectedConversationID {
                return outputByConversation[id] ?? OutputState()
            }
            return unscopedOutput
        }
        set {
            if let id = outputWriteTargetID ?? selectedConversationID {
                outputByConversation[id] = newValue
            } else {
                unscopedOutput = newValue
            }
        }
    }

    public var outputPromptText: String {
        get { outputState.promptText }
        set { var state = outputState; state.promptText = newValue; outputState = state }
    }
    public var outputAssistantPrefix: String {
        get { outputState.assistantPrefix }
        set { var state = outputState; state.assistantPrefix = newValue; outputState = state }
    }
    public var outputImageAttachments: [AppImageAttachment] {
        get { outputState.images }
        set { var state = outputState; state.images = newValue; outputState = state }
    }
    public var outputDocumentAttachments: [AppDocumentAttachment] {
        get { outputState.documents }
        set { var state = outputState; state.documents = newValue; outputState = state }
    }
    /// Hard links this session's runs staged so the transcript keeps showing
    /// what was sent. Released when the conversation itself moves on, not when
    /// a message is folded into history: a chat whose images could not be saved
    /// to the archive is still drawing — and still sending — these.
    var retainedRunImages: [AppImageAttachment] = []
    /// Whether the exchange in the output slot has already been folded into
    /// `conversation`. The slot is kept afterwards — the copy commands and the
    /// diagnostics still describe the last run — so the transcript needs to be
    /// told, or it draws the same exchange twice.
    public internal(set) var outputTurnIsRecorded: Bool {
        get { outputState.turnIsRecorded }
        set { var state = outputState; state.turnIsRecorded = newValue; outputState = state }
    }
    public var outputText: String {
        get { outputState.text }
        set { var state = outputState; state.text = newValue; outputState = state }
    }
    public var outputThinkingText: String {
        get { outputState.thinking }
        set { var state = outputState; state.thinking = newValue; outputState = state }
    }
    /// Tool work for the answer in the output slot: what is running or ran,
    /// the finished rounds, and the sources found so far.
    public var outputToolActivities: [AppToolActivity] {
        get { outputState.toolActivities }
        set { var state = outputState; state.toolActivities = newValue; outputState = state }
    }
    /// How many of `outputToolActivities` belong to finished rounds; the
    /// rest are the round in progress.
    public var outputFinishedToolActivityCount: Int {
        get { outputState.finishedToolActivityCount }
        set { var state = outputState; state.finishedToolActivityCount = newValue; outputState = state }
    }
    /// The round in progress: running calls, and retries of a malformed call.
    public var outputCurrentToolActivities: [AppToolActivity] {
        Array(outputToolActivities.dropFirst(outputFinishedToolActivityCount))
    }
    public var outputToolRounds: [AppToolRound] {
        get { outputState.toolRounds }
        set { var state = outputState; state.toolRounds = newValue; outputState = state }
    }
    public var outputSources: [AppSource] {
        get { outputState.sources }
        set { var state = outputState; state.sources = newValue; outputState = state }
    }
    public var outputCapabilities: AppChatCapabilities {
        get { outputState.capabilities }
        set { var state = outputState; state.capabilities = newValue; outputState = state }
    }
    public var conversation: [AppChatTurn] = []
    public var runIdentity = 0
    public private(set) var conversations: [AppConversationRecord] = []
    public private(set) var selectedConversationID: UUID?
    /// Why chats are not being saved or shown, in words for the user.
    public private(set) var persistenceError: String?

    private let repository: AppConversationRepository?
    private var archive = AppConversationArchive()
    private var persistenceIsReadOnly = false
    private var lastSaveError: String?
    /// Whether this store has read or written the archive. Until it has, one
    /// it knows nothing about can appear, on a drive that was away.
    private var knowsArchive = false
    /// The turn each sub-agent was started with. The chat can be edited or
    /// continued once its task is stopped, and the stopped runner's last
    /// updates must not land on what came after.
    private var delegatedTurnIDs: [UUID: UUID] = [:]

    public init(repository: AppConversationRepository? = nil) {
        self.repository = repository
        guard let repository else { return }
        do {
            knowsArchive = repository.hasArchive
            archive = try repository.load()
            conversations = Self.restored(archive)
            selectedConversationID = archive.selectedConversationID.flatMap { selected in
                conversations.contains(where: { $0.id == selected }) ? selected : nil
            } ?? conversations.first?.id
            restoreSelectedTurns()
        } catch {
            keepUnreadableArchive(repository, error)
        }
    }

    private static func restored(_ archive: AppConversationArchive) -> [AppConversationRecord] {
        archive.conversations.map { record in
            var copy = record
            if copy.subagentStatus == .running || copy.subagentStatus == .queued || copy.subagentStatus == .waiting {
                copy.subagentStatus = .cancelled
            }
            return copy
        }.sorted { $0.updatedAt > $1.updatedAt }
    }

    /// Do not overwrite an archive this build cannot understand or decode.
    /// The in-memory chat remains usable.
    private func keepUnreadableArchive(_ repository: AppConversationRepository, _ error: any Error) {
        if case .newerSchema? = error as? AppConversationPersistenceError {
            persistenceError = "Your chats were saved by a newer version of TUFF. Update TUFF to see them. Until then, new chats aren't saved. The saved chats haven't been changed."
        } else {
            persistenceError = "TUFF couldn't read your saved chats, so they aren't shown and new chats aren't saved. The file hasn't been changed: \(repository.archiveURL.path)"
        }
        persistenceIsReadOnly = true
    }

    public static func persistentDefault() -> AppConversationStore {
        AppConversationStore(repository: AppConversationRepository())
    }

    public var selectedConversation: AppConversationRecord? {
        guard let selectedConversationID else { return nil }
        return conversations.first { $0.id == selectedConversationID }
    }

    public var topLevelConversations: [AppConversationRecord] {
        conversations.filter { $0.parentConversationID == nil }
    }

    public func children(of parentID: UUID) -> [AppConversationRecord] {
        conversations.filter { $0.parentConversationID == parentID }
            .sorted { $0.createdAt < $1.createdAt }
    }

    public func parent(of childID: UUID) -> AppConversationRecord? {
        guard let parentID = conversations.first(where: { $0.id == childID })?.parentConversationID else {
            return nil
        }
        return conversations.first { $0.id == parentID }
    }

    public func setSidebarState(_ state: AppConversationSidebarState, for id: UUID) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        let normalized: AppConversationSidebarState = state == .done ? .done : .settled
        guard conversations[index].sidebarState != normalized else { return }
        conversations[index].sidebarState = normalized
        persistArchive()
    }

    public func createSubagentConversation(
        parentID: UUID,
        task: String,
        modelID: String,
        capabilities: AppChatCapabilities,
        inheritedLocalContext: Bool = false,
        inheritedWebContent: Bool = false,
        now: Date = Date()
    ) -> UUID {
        let id = UUID()
        let turn = AppPersistedChatTurn(
            prompt: task,
            response: "",
            modelID: modelID,
            capabilities: capabilities)
        let record = AppConversationRecord(
            id: id,
            title: Self.automaticTitle(for: task),
            modelID: modelID,
            createdAt: now,
            updatedAt: now,
            turns: [turn],
            sidebarState: .settled,
            parentConversationID: parentID,
            subagentStatus: .running,
            inheritedLocalContext: inheritedLocalContext ? true : nil,
            inheritedWebContent: inheritedWebContent ? true : nil)
        conversations.insert(record, at: 0)
        delegatedTurnIDs[id] = turn.id
        persistArchive()
        return id
    }

    public func updateSubagentTurn(
        childID: UUID,
        status: AppSubagentStatus,
        response: String,
        thinking: String,
        toolRounds: [AppToolRound],
        sources: [AppSource],
        now: Date = Date()
    ) {
        guard let index = conversations.firstIndex(where: { $0.id == childID }),
              let turn = conversations[index].turns.firstIndex(where: { $0.id == delegatedTurnIDs[childID] }) else { return }
        // A message sent in this chat since then has a status of its own.
        if turn == conversations[index].turns.count - 1 { conversations[index].subagentStatus = status }
        conversations[index].updatedAt = now
        conversations[index].turns[turn].response = response
        conversations[index].turns[turn].thinking = thinking.isEmpty ? nil : thinking
        conversations[index].turns[turn].toolRounds = toolRounds
        conversations[index].turns[turn].sources = sources
        if selectedConversationID == childID {
            restoreSelectedTurns()
        }
        if status == .finished || status == .failed || status == .cancelled {
            persistArchive()
        }
    }

    public func setSubagentStatus(_ status: AppSubagentStatus, for childID: UUID) {
        guard let index = conversations.firstIndex(where: { $0.id == childID }) else { return }
        guard conversations[index].subagentStatus != status else { return }
        conversations[index].subagentStatus = status
        persistArchive()
    }

    // MARK: Cross-chat context helpers

    public func listOtherChats(excluding excludedID: UUID?, limit: Int) -> AppCrossChatResult {
        let items = conversations
            .filter { $0.id != excludedID && !$0.turns.isEmpty }
            .prefix(max(1, min(20, limit)))
        guard !items.isEmpty else {
            return AppCrossChatResult(text: "No other saved chats found.", summary: "No other chats")
        }
        let formatter = ISO8601DateFormatter()
        let lines = items.map { chat -> String in
            let parentNote = chat.parentConversationID.map { " [sub-agent of \($0.uuidString)]" } ?? ""
            return "- \(chat.title)\(parentNote) (id: \(chat.id.uuidString), turns: \(chat.turns.count), updated: \(formatter.string(from: chat.updatedAt)))"
        }
        return AppCrossChatResult(
            text: "Other saved chats:\n" + lines.joined(separator: "\n"),
            summary: "Listed \(items.count) chat\(items.count == 1 ? "" : "s")",
            referencedIDs: items.map(\.id))
    }

    public func searchOtherChats(query: String, excluding excludedID: UUID?, limit: Int) -> AppCrossChatResult {
        let needle = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        guard !needle.isEmpty else {
            return AppCrossChatResult(text: "Empty query.", summary: "Empty query")
        }
        var blocks: [String] = []
        var ids: [UUID] = []
        let cap = max(1, min(10, limit))
        for chat in conversations where chat.id != excludedID && !chat.turns.isEmpty {
            let titleMatch = chat.title.lowercased().contains(needle)
            let matchedTurn = chat.turns.first {
                $0.prompt.lowercased().contains(needle) || $0.response.lowercased().contains(needle)
            }
            guard titleMatch || matchedTurn != nil else { continue }
            var snippet = ""
            if let turn = matchedTurn {
                let source = turn.response.lowercased().contains(needle) ? turn.response : turn.prompt
                if let range = source.range(of: needle, options: [.caseInsensitive]) {
                    let start = source.index(range.lowerBound, offsetBy: -80, limitedBy: source.startIndex) ?? source.startIndex
                    let end = source.index(range.upperBound, offsetBy: 160, limitedBy: source.endIndex) ?? source.endIndex
                    snippet = String(source[start..<end]).replacingOccurrences(of: "\n", with: " ")
                } else {
                    snippet = String(source.prefix(200)).replacingOccurrences(of: "\n", with: " ")
                }
            }
            blocks.append("[\(chat.title)] (id: \(chat.id.uuidString))\n\(snippet)")
            ids.append(chat.id)
            if blocks.count >= cap { break }
        }
        guard !blocks.isEmpty else {
            return AppCrossChatResult(text: "No other chats matched \"\(query)\".", summary: "No matching chats")
        }
        return AppCrossChatResult(
            text: "Matching chats for \"\(query)\":\n\n" + blocks.joined(separator: "\n\n"),
            summary: "Found \(ids.count) chat\(ids.count == 1 ? "" : "s")",
            referencedIDs: ids)
    }

    public func readOtherChat(id: UUID, excluding excludedID: UUID?, turnLimit: Int) -> AppCrossChatResult {
        guard id != excludedID else {
            return AppCrossChatResult(text: "That is the current chat.", summary: "Current chat")
        }
        guard let chat = conversations.first(where: { $0.id == id }) else {
            return AppCrossChatResult(text: "No saved chat found with id \(id.uuidString).", summary: "Chat not found")
        }
        let turns = chat.turns.suffix(max(1, min(20, turnLimit)))
        let body = turns.enumerated().map { idx, turn -> String in
            let user = String(turn.prompt.prefix(600))
            let reply = String(turn.response.prefix(1200))
            return "Turn \(idx + 1)\nUser: \(user)\nAssistant: \(reply)"
        }.joined(separator: "\n\n")
        return AppCrossChatResult(
            text: "Chat: \(chat.title) (id: \(chat.id.uuidString))\n\n\(body)",
            summary: "Read \(chat.title)",
            referencedIDs: [chat.id])
    }

    public func startNewConversation(modelID: String, now: Date = Date()) {
        let record = AppConversationRecord(
            modelID: modelID, createdAt: now, updatedAt: now, sidebarState: .done)
        if selectedConversationID == nil, !unscopedDraft.isEmpty {
            draftByConversation[record.id] = unscopedDraft
            unscopedDraft = DraftState()
        }
        discardEmptyConversations(keeping: record.id)
        conversations.insert(record, at: 0)
        selectedConversationID = record.id
        conversation = []
        clearPendingTurn()
        outputPromptText = ""
        outputImageAttachments = []
        outputDocumentAttachments = []
        outputText = ""
        outputThinkingText = ""
        clearOutputTools()
        outputTurnIsRecorded = false
        persistArchive()
    }

    /// Point the selected conversation at another model, keeping its history.
    /// Switching models mid-chat re-renders that history through the new
    /// model's prompt format on the next turn, so the chat continues rather
    /// than starting over.
    public func rebindConversation(to modelID: String) {
        guard let selectedConversationID,
              let index = conversations.firstIndex(where: { $0.id == selectedConversationID })
        else { return }
        conversations[index].modelID = modelID
        conversations[index].updatedAt = Date()
        moveConversationToFront(at: index)
        persistArchive()
    }

    public func selectConversation(id: UUID) {
        guard conversations.contains(where: { $0.id == id }) else { return }
        discardEmptyConversations(keeping: id)
        selectedConversationID = id
        restoreSelectedTurns()
        persistArchive()
    }

    /// Drops every turn from `turnID` onward, and hands back the one that was
    /// removed so it can be sent again.
    ///
    /// This is what regenerate and edit-and-resend are built on: an answer is
    /// replaced by rewinding to the message that produced it, rather than by
    /// mutating a turn in place.
    @discardableResult
    public func truncate(from turnID: UUID) -> AppPersistedChatTurn? {
        guard let selectedConversationID,
              let index = conversations.firstIndex(where: { $0.id == selectedConversationID }),
              let turnIndex = conversations[index].turns.firstIndex(
                where: { $0.id == turnID }) else { return nil }
        let removed = conversations[index].turns[turnIndex]
        conversations[index].turns.removeSubrange(turnIndex...)
        conversations[index].updatedAt = Date()
        // The saved state still holds the removed turns.
        removeSavedState(conversationID: selectedConversationID)
        // The attachment files stay: an image is shared by every turn that
        // carries it forward, and this chat may still hold earlier ones. The
        // directory goes when the chat does.
        restoreSelectedTurns()
        outputAssistantPrefix = ""
        outputPromptText = ""
        outputImageAttachments = []
        outputDocumentAttachments = []
        outputText = ""
        outputThinkingText = ""
        clearOutputTools()
        outputTurnIsRecorded = false
        clearPendingTurn()
        persistArchive()
        return removed
    }

    /// Undoes a `truncate` that took only this last turn.
    func putBack(_ turn: AppPersistedChatTurn, in conversationID: UUID) {
        guard let index = conversations.firstIndex(where: { $0.id == conversationID }),
              !conversations[index].turns.contains(where: { $0.id == turn.id }) else { return }
        conversations[index].turns.append(turn)
        if selectedConversationID == conversationID { restoreSelectedTurns() }
        persistArchive()
    }

    public func renameConversation(id: UUID, title: String) {
        let cleaned = Self.cleanedTitle(title)
        guard !cleaned.isEmpty,
              let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        conversations[index].title = cleaned
        conversations[index].updatedAt = Date()
        moveConversationToFront(at: index)
        persistArchive()
    }

    public func deleteConversation(id: UUID) {
        guard conversations.contains(where: { $0.id == id }) else { return }
        let childIDs = conversations.filter { $0.parentConversationID == id }.map(\.id)
        let removedIDs = Set([id] + childIDs)
        conversations.removeAll { removedIDs.contains($0.id) }
        for removed in removedIDs {
            outputByConversation.removeValue(forKey: removed)
            draftByConversation.removeValue(forKey: removed)
            pendingTurns.removeValue(forKey: removed)
            delegatedTurnIDs.removeValue(forKey: removed)
            do {
                try repository?.deleteAttachments(conversationID: removed)
            } catch {
                persistenceError = "The deleted chat's images couldn't be removed: \(error.localizedDescription)"
            }
            removeSavedState(conversationID: removed)
        }
        if let selected = selectedConversationID, removedIDs.contains(selected) {
            selectedConversationID = conversations.first(where: { $0.parentConversationID == nil })?.id
                ?? conversations.first?.id
            outputPromptText = ""
            outputImageAttachments = []
            outputDocumentAttachments = []
            outputText = ""
            outputThinkingText = ""
            clearOutputTools()
            outputTurnIsRecorded = false
            restoreSelectedTurns()
        }
        persistArchive()
    }

    /// The engine saves a chat's computed state so it can resume after a
    /// restart. That state is the conversation in another form, so it goes
    /// when the conversation does.
    private func removeSavedState(conversationID: UUID) {
        let key = conversationID.uuidString
        Task.detached(priority: .utility) {
            TUFFPrefixSnapshotLocation.removeChatSnapshots(conversationKey: key)
        }
    }

    /// The turn that has been sent but not yet answered, and the chat it went
    /// into. Nil whenever no run is in flight.
    private struct PendingTurn {
        let turnID: UUID
        let attachments: [AppConversationAttachment]
        let stagedAttachments: [AppImageAttachment]
    }
    private var pendingTurns: [UUID: PendingTurn] = [:]

    /// Saves a message the moment it is sent, before a single token comes back.
    ///
    /// A chat used to come into existence only when an answer finished, so a
    /// run stopped halfway — or one the app was quit during — left nothing at
    /// all: no chat in the sidebar, no title, nothing on disk. Stopping the
    /// model was indistinguishable from never having asked.
    ///
    /// The turn is written to the archive here and stays out of `conversation`,
    /// which is the transcript's history: the message being generated is drawn
    /// from the live output slot instead, so it keeps the streaming fast path.
    /// `completeTurn` moves it across when the run ends.
    public func beginTurn(
        _ turn: AppChatTurn,
        attachments: [AppImageAttachment],
        modelID: String,
        now: Date = Date()
    ) {
        var index: Int
        if let selectedConversationID,
           let selected = conversations.firstIndex(where: { $0.id == selectedConversationID }),
           conversations[selected].modelID == modelID {
            index = selected
        } else {
            let record = AppConversationRecord(
                modelID: modelID, createdAt: now, updatedAt: now, sidebarState: .done)
            // The caller filled the output slot before the chat existed.
            // Carry that slot to the new chat instead of dropping it with the
            // slot of whichever chat was selected.
            // The composer draft (text, files, images) travels the same way:
            // what was composed is what is being sent.
            let pending = outputState
            let draft: DraftState
            if let previous = selectedConversationID {
                outputByConversation.removeValue(forKey: previous)
                draft = draftByConversation.removeValue(forKey: previous) ?? DraftState()
            } else {
                unscopedOutput = OutputState()
                draft = unscopedDraft
                unscopedDraft = DraftState()
            }
            conversations.insert(record, at: 0)
            selectedConversationID = record.id
            outputByConversation[record.id] = pending
            draftByConversation[record.id] = draft
            index = 0
        }

        let durableAttachments: [AppConversationAttachment]
        do {
            durableAttachments = try repository?.persistAttachments(
                attachments,
                conversationID: conversations[index].id) ?? []
        } catch {
            // The text is still useful and remains model context. Image
            // persistence fails visibly instead of pretending the images were
            // saved when their managed copies do not exist.
            persistenceError = "The images in this message couldn't be saved with the chat: \(error.localizedDescription)"
            durableAttachments = []
        }

        conversations[index].turns.append(AppPersistedChatTurn(
            id: turn.id,
            prompt: turn.prompt,
            response: turn.response,
            thinking: nil,
            attachments: durableAttachments,
            documents: turn.documents,
            modelID: modelID,
            capabilities: turn.capabilities))
        if conversations[index].title == "New Chat" {
            conversations[index].title = Self.automaticTitle(for: Self.titleSource(turn))
        }
        conversations[index].updatedAt = now
        moveConversationToFront(at: index)
        let conversationID = conversations.first {
            $0.turns.contains(where: { $0.id == turn.id })
        }?.id ?? conversations[0].id
        pendingTurns[conversationID] = PendingTurn(
            turnID: turn.id, attachments: durableAttachments,
            stagedAttachments: attachments)
        persistArchive()
    }

    /// Files the answer, whatever the run produced, and folds the turn into
    /// history.
    ///
    /// Called for every terminal outcome, not only a clean finish: an answer
    /// cut off halfway is what the reader has, and throwing it away was the
    /// behaviour this replaced.
    public func clearOutputTools() {
        outputToolActivities = []
        outputFinishedToolActivityCount = 0
        outputToolRounds = []
        outputSources = []
        outputCapabilities = .none
    }

    /// The next citation number in the selected chat: sources are numbered
    /// across the whole chat so a number never means two things.
    public var nextSourceID: Int {
        (conversation.flatMap(\.sources).map(\.id).max() ?? 0) + 1
    }

    public func completeTurn(
        response: String,
        thinking: String?,
        toolRounds: [AppToolRound] = [],
        sources: [AppSource] = [],
        now: Date = Date()
    ) {
        let targetID = outputWriteTargetID ?? selectedConversationID
        guard let targetID, let pending = pendingTurns[targetID],
              let index = conversations.firstIndex(
                where: { $0.id == targetID }),
              let turnIndex = conversations[index].turns.firstIndex(
                where: { $0.id == pending.turnID }) else { return }
        conversations[index].turns[turnIndex].response = response
        conversations[index].turns[turnIndex].thinking = thinking
        conversations[index].turns[turnIndex].toolRounds = toolRounds
        conversations[index].turns[turnIndex].sources = sources
        conversations[index].updatedAt = now
        moveConversationToFront(at: index)

        // The saved copies, not the run's staged links: the next run releases
        // those, and the turn has to keep showing — and re-sending — its images
        // long after that. When nothing durable was written, the staged copies
        // are all there is, which is the same reach the display had before.
        var recorded = conversations.first { $0.id == targetID }?
            .turns.first { $0.id == pending.turnID }?.chatTurn
            ?? AppChatTurn(prompt: "", response: response)
        let resolved = pending.attachments.compactMap { try? repository?.resolve($0) }
        recorded.images = resolved.count == pending.stagedAttachments.count
            ? resolved : pending.stagedAttachments
        if selectedConversationID == targetID { conversation.append(recorded) }
        outputTurnIsRecorded = true
        clearPendingTurn(conversationID: targetID)
        persistArchive()
    }

    private func clearPendingTurn(conversationID: UUID? = nil) {
        let id = conversationID ?? outputWriteTargetID ?? selectedConversationID
        if let id { pendingTurns.removeValue(forKey: id) }
    }

    func beginOutputUpdate(for conversationID: UUID?) { outputWriteTargetID = conversationID }
    func endOutputUpdate() { outputWriteTargetID = nil }
    public func sessionID(for conversationID: UUID) -> UUID {
        if let existing = sessionIDs[conversationID] { return existing }
        let id = UUID()
        sessionIDs[conversationID] = id
        return id
    }

    func existingSessionID(for conversationID: UUID) -> UUID? { sessionIDs[conversationID] }
    var existingSessionIDs: [UUID: UUID] { sessionIDs }
    func forgetSessionID(_ sessionID: UUID, for conversationID: UUID) {
        if sessionIDs[conversationID] == sessionID { sessionIDs.removeValue(forKey: conversationID) }
    }

    /// A whole exchange at once, for a caller that already has the answer.
    ///
    /// The app always goes through `beginTurn` and `completeTurn`, because a run
    /// has a gap between the two. This is the same thing with no gap.
    public func recordCompletedTurn(
        _ turn: AppChatTurn,
        attachments: [AppImageAttachment],
        modelID: String,
        now: Date = Date()
    ) {
        beginTurn(turn, attachments: attachments, modelID: modelID, now: now)
        completeTurn(response: turn.response, thinking: turn.thinking, now: now)
    }

    /// What a chat is named after: the typed message, or the first thing
    /// attached when nothing was typed.
    private static func titleSource(_ turn: AppChatTurn) -> String {
        if !turn.prompt.isEmpty { return turn.prompt }
        if let document = turn.documents.first { return document.displayName }
        return turn.images.first?.displayName ?? ""
    }

    /// Drops saved chats that never received a turn, except the one being
    /// opened.
    ///
    /// A chat is written to disk the moment New Chat is pressed, so one
    /// abandoned before its first message stayed in the list forever as another
    /// identical row called "New Chat". That was survivable while the list only
    /// appeared on the Chat screen; now that it is always on screen, a week of
    /// use buries the real chats under them. A chat with a turn in it is never
    /// touched.
    private func discardEmptyConversations(keeping keptID: UUID?) {
        let parentIDs = Set(conversations.compactMap(\.parentConversationID))
        let discarded = conversations.filter {
            $0.turns.isEmpty && $0.id != keptID && !$0.isSubagent
                && !parentIDs.contains($0.id)
                && (draftByConversation[$0.id]?.isEmpty ?? true)
        }
        guard !discarded.isEmpty else { return }
        let ids = Set(discarded.map(\.id))
        conversations.removeAll { ids.contains($0.id) }
        for record in discarded {
            outputByConversation.removeValue(forKey: record.id)
            draftByConversation.removeValue(forKey: record.id)
            pendingTurns.removeValue(forKey: record.id)
            // An empty chat has recorded no turn, so it can own no attachment.
            // Asking anyway costs nothing and cannot strand one.
            try? repository?.deleteAttachments(conversationID: record.id)
        }
        if let current = selectedConversationID,
           !conversations.contains(where: { $0.id == current }) {
            selectedConversationID = keptID ?? conversations.first?.id
        }
    }

    private func restoreSelectedTurns() {
        guard let record = selectedConversation else {
            conversation = []
            return
        }
        // A pending turn is already displayed by this chat's live output
        // slot. Restoring it as history duplicates it on a switch back and
        // appends another copy when the answer finishes.
        let pendingID = pendingTurns[record.id]?.turnID
        conversation = record.turns.filter { $0.id != pendingID }.map { persisted in
            var turn = persisted.chatTurn
            turn.images = persisted.attachments.compactMap {
                try? repository?.resolve($0)
            }
            return turn
        }
    }

    private func persistArchive() {
        guard let repository, !persistenceIsReadOnly else { return }
        if !knowsArchive, repository.hasArchive {
            // Saved chats that weren't there when TUFF opened. They join the
            // list, at the end so that callers' indices still hold.
            do {
                let found = Self.restored(try repository.load())
                let known = Set(conversations.map(\.id))
                conversations += found.filter { !known.contains($0.id) }
                knowsArchive = true
            } catch {
                keepUnreadableArchive(repository, error)
                return
            }
        }
        archive = AppConversationArchive(
            selectedConversationID: selectedConversationID,
            conversations: conversations)
        do {
            try repository.save(archive)
            knowsArchive = true
            if lastSaveError == persistenceError { persistenceError = nil }
            lastSaveError = nil
        } catch {
            // The disk may be full or a drive away. The next change tries again.
            persistenceError = "TUFF couldn't save your chats: \(error.localizedDescription) It will try again when a chat changes."
            lastSaveError = persistenceError
        }
    }

    public func dismissPersistenceError() { persistenceError = nil }

    private func moveConversationToFront(at index: Int) {
        guard index > 0 else { return }
        let record = conversations.remove(at: index)
        conversations.insert(record, at: 0)
    }

    public static func automaticTitle(for prompt: String) -> String {
        let cleaned = cleanedTitle(prompt)
        guard cleaned.count > 52 else { return cleaned.isEmpty ? "New Chat" : cleaned }
        let end = cleaned.index(cleaned.startIndex, offsetBy: 49)
        return String(cleaned[..<end]).trimmingCharacters(in: .whitespaces) + "…"
    }

    private static func cleanedTitle(_ value: String) -> String {
        value.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    /// Cleans a model-generated chat title: drops reasoning tags, quotes,
    /// newlines, and trailing punctuation, keeping it short for the sidebar.
    public static func sanitizedGeneratedTitle(_ raw: String, maxLength: Int = 20) -> String? {
        var text = raw
        if let endThink = text.range(of: "</think>", options: [.caseInsensitive, .backwards]) {
            text = String(text[endThink.upperBound...])
        }
        // Take the first non-empty line, drop common labels/quotes/punctuation.
        let firstLine = text.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .first(where: { !$0.isEmpty }) ?? ""
        var cleaned = firstLine
        for prefix in ["title:", "chat title:"] where cleaned.lowercased().hasPrefix(prefix) {
            cleaned = String(cleaned.dropFirst(prefix.count))
        }
        let stripSet = CharacterSet.whitespacesAndNewlines
            .union(CharacterSet(charactersIn: "\"'`“”‘’*#:.-—–"))
        cleaned = cleaned.trimmingCharacters(in: stripSet)
        cleaned = cleanedTitle(cleaned)
        guard !cleaned.isEmpty else { return nil }
        if cleaned.count > maxLength {
            let cut = cleaned.index(cleaned.startIndex, offsetBy: maxLength)
            let prefix = String(cleaned[..<cut])
            if let lastSpace = prefix.lastIndex(of: " "), prefix.distance(from: prefix.startIndex, to: lastSpace) >= 6 {
                cleaned = String(prefix[..<lastSpace]).trimmingCharacters(in: stripSet)
            } else {
                cleaned = prefix.trimmingCharacters(in: stripSet)
            }
        }
        return cleaned.isEmpty ? nil : cleaned
    }
}

/// Download, selection, and optional add-on state for the model library.
@MainActor
@Observable
public final class AppModelLibraryStore {
    public var modelPathText = ""
    public var installs: [ModelInstallCoordinator] = []
    public var selectedModelID = ""
    public var isConfirmingVisionPackRemoval = false
    public var visionInstallETAPresentation: DownloadETAPresentation = .hidden
    public var visionInstallETAText: String?
    public var visionInstallState: AppModelInstallState = .idle
    public var visionActivationProgress: Double?
    public var visionInstallReadiness: AppModelInstallReadiness = .checking
    public var visionInstallationStatus: AppVisionPackInstallationStatus = .missing
    public var visionInstallTargetModelID: String?

    public init() {}
}

/// User-configurable defaults and observable profiles, persisted by AppModel.
@MainActor
@Observable
public final class AppSettingsStore {
    public var runtimeOptions = AppRuntimeOptions()
    public var automaticMemory = true
    public var automaticMemoryProfile: AppAutomaticMemoryProfile = .balanced
    public var maxNewTokensOverride: Int?
    public var reasoning: ChatReasoning = .off
    public var reasoningEffort: GPTOSSReasoningEffort = .medium
    public var preserveThinking = false
    public var maxContextTokens = 4_096
    public var temperature = 0.2
    public var topKEnabled = true
    public var topK = 64
    public var topPEnabled = true
    public var topP = 0.95
    public var newlineShortcut: AppNewlineShortcut = .shiftReturn
    public var showPromptExamples = true
    public var sentPromptBehavior: AppSentPromptBehavior = .keep
    public var loadModelOnLaunch = false
    public var smoothStreaming = true
    public var fasterReplies = true
    public var appearanceMode: AppAppearanceMode = .system
    public var windowTransparency = 0.7
    public var accentColorMode: AppAccentColorMode = .appDefault
    public var customAccentColorHex: String = AppHexColor.defaultPurple.hexString
    public var zoomLevel: AppZoomLevel = .default
    public var webSearchEnabled = false
    public var pauseWebSearchWhenOffline = false
    public var runWebInSandbox = false
    public var runFilesInSandbox = false
    public var fileSearchEnabled = false
    public var codingWriteEnabled = false
    public var codingReviewEnabled = false
    public var codingCommandEnabled = false
    public var codingNetworkEnabled = false
    public var codingFolderID: String?
    public var mcpEnabled = false
    public var subagentEnabled = false
    public var crossChatContextEnabled = false
    public var searchProvider: AppSearchProviderKind = .duckDuckGo
    public var webSearchWikipediaFallback: Bool = true
    public var titleGenerationTiming: AppTitleGenerationTiming = .afterFirstReply
    public var titleGenerationModelID = ""
    /// App-wide escape hatch from the hardware and memory gates.
    public var bypassModelRestrictions = false
    /// The selected model's system prompt, loaded from its profile.
    public var systemPrompt = ""
    /// Observable stored profiles, including manual values hidden by Auto.
    public internal(set) var modelProfiles: [String: AppModelSettingsProfile] = [:]

    public init() {}
}

/// Chat's inference state. The inference client and task ownership stay in
/// AppModel.
@MainActor
@Observable
public final class AppSharedInferenceStore {
    public var runState: AppRunState = .idle
    public var diagnostics: AppDiagnostics?
    public var error: AppInferenceError?
    public var loadState: AppModelLoadState = .notLoaded
    public var loadedRuntimeKey: AppLoadedRuntimeKey?
    public var phase: AppGenerationPhase = .idle
    public var liveTokenCount = 0
    public var liveElapsedDecodeSeconds = 0.0
    public var livePrefillDone = 0
    public var livePrefillTotal = 0
    public var liveMemoryBytes: UInt64?
    public var liveResidentBytes: UInt64?
    public var liveModelFileBytes: UInt64?
    public var visionTowerMappedBytes: UInt64?
    public var isCancellationPending = false

    public init() {}
}
