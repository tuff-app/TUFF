import TUFFAppCore
import TUFFMacPresentation
import SwiftUI

/// Model providers: OpenAI-compatible servers and Anthropic. Adding one is
/// the only way their models appear in TUFF; with none, nothing is sent.
struct ProvidersSettingsView: View {
    @Bindable var model: AppModel
    @State private var editing: ProviderDraft?
    @State private var removing: RemoteProvider?

    private var store: AppRemoteProviderStore { model.providerStore }

    var body: some View {
        Form {
            Section("Providers") {
                if let problem = store.loadProblem {
                    Label(problem, systemImage: "exclamationmark.triangle")
                        .settingsNote(tone: .warning)
                }
                if let problem = store.serverKeysProblem {
                    Label(problem, systemImage: "exclamationmark.triangle")
                        .settingsNote(tone: .warning)
                }
                if store.providers.isEmpty {
                    Text("No providers. Local models stay the default, and TUFF sends nothing to a model provider until you add one.")
                        .settingsNote()
                }
                ForEach(store.providers) { provider in
                    providerRow(provider)
                }
                Menu("Add Provider") {
                    ForEach(ProviderPreset.allCases) { preset in
                        Button(preset.title) { editing = ProviderDraft(preset: preset) }
                    }
                }
                .fixedSize()
                .disabled(store.loadProblem != nil)
            }
            Section("Privacy") {
                Text("Chats with a provider's model send your messages, attachments, the system prompt and tool results to that provider. Tools still run on this Mac, with the same limits as for local models.")
                    .settingsNote()
                Text("API keys are kept in your Keychain. They are sent only to the provider's own address, and never written to chats, settings, logs or bug reports.")
                    .settingsNote()
            }
        }
        .formStyle(TUFFFormStyle())
        .scrollContentBackground(.hidden)
        .animation(TUFFMotion.standard, value: store.providers)
        .onAppear { store.refreshKeyPresence() }
        .sheet(item: $editing) { draft in
            ProviderEditor(store: store, draft: draft)
        }
        .tuffConfirm("Remove \(removing?.name ?? "this provider")?",
                     isPresented: Binding(get: { removing != nil }, set: { if !$0 { removing = nil } }),
                     message: "Its models leave the model menu and its key is deleted from your Keychain. Chats that used it are kept.",
                     symbol: "cloud", confirm: "Remove") {
            if let removing { try? store.remove(id: removing.id) }
        }
    }

    private func providerRow(_ provider: RemoteProvider) -> some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 2) {
                Text(provider.name).appFont(.body.weight(.medium))
                Text(rowDetail(provider))
                    .appFont(.caption)
                    .foregroundStyle(TUFFDesign.secondaryTextColor)
                    .lineLimit(2)
            }
            Spacer()
            Button("Edit") { editing = ProviderDraft(provider: provider) }
                .accessibilityLabel("Edit \(provider.name)")
            Button("Remove", role: .destructive) { removing = provider }
                .disabled(model.isRunning)
                .accessibilityLabel("Remove \(provider.name)")
        }
    }

    private func rowDetail(_ provider: RemoteProvider) -> String {
        var parts = [provider.kind.displayName, provider.baseURL]
        parts.append(provider.models.count == 1 ? "1 model" : "\(provider.models.count) models")
        if store.keyPresence[provider.id] == true { parts.append("key saved") }
        if provider.servesBackgroundAPI { parts.append("Background API") }
        return parts.joined(separator: " \u{00B7} ")
    }
}

/// Starting points for a new provider. Only the fields differ.
enum ProviderPreset: String, CaseIterable, Identifiable {
    case openAI, anthropic, openRouter, ollama, lmStudio, other

    var id: String { rawValue }

    var title: String {
        switch self {
        case .openAI: "OpenAI"
        case .anthropic: "Anthropic"
        case .openRouter: "OpenRouter"
        case .ollama: "Ollama"
        case .lmStudio: "LM Studio"
        case .other: "Other OpenAI-Compatible Server"
        }
    }

    var kind: RemoteProviderKind { self == .anthropic ? .anthropic : .openAICompatible }

    var baseURL: String {
        switch self {
        case .openAI: "https://api.openai.com/v1"
        case .anthropic: "https://api.anthropic.com"
        case .openRouter: "https://openrouter.ai/api/v1"
        case .ollama: "http://localhost:11434/v1"
        case .lmStudio: "http://localhost:1234/v1"
        case .other: ""
        }
    }
}

/// A provider being added or edited, and the key typed for it.
struct ProviderDraft: Identifiable {
    let id = UUID()
    var provider: RemoteProvider
    var isNew: Bool

    init(preset: ProviderPreset) {
        provider = RemoteProvider(id: "", name: preset == .other ? "" : preset.title,
                                  kind: preset.kind, baseURL: preset.baseURL)
        isNew = true
    }

    init(provider: RemoteProvider) {
        self.provider = provider
        isNew = false
    }
}

private struct ProviderEditor: View {
    let store: AppRemoteProviderStore
    @State var draft: ProviderDraft
    @Environment(\.dismiss) private var dismiss
    @State private var typedKey = ""
    @State private var removesKey = false
    @State private var newModel = ""
    @State private var listed: [RemoteProviderModel] = []
    @State private var checking = false
    @State private var checkMessage: String?
    @State private var checkFailed = false
    @State private var saveError: String?
    @State private var checkTask: Task<Void, Never>?

    private var hasSavedKey: Bool {
        !draft.isNew && store.keyPresence[draft.provider.id] == true
            && store.providers.first { $0.id == draft.provider.id }?.origin == draft.provider.origin
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Form {
                Section(draft.isNew ? "Add Provider" : "Edit \(draft.provider.name)") {
                    TextField("Name", text: $draft.provider.name)
                    if draft.isNew {
                        Picker("API", selection: $draft.provider.kind) {
                            ForEach(RemoteProviderKind.allCases) { Text($0.displayName).tag($0) }
                        }
                    } else {
                        LabeledContent("API", value: draft.provider.kind.displayName)
                    }
                    TextField("Base URL", text: $draft.provider.baseURL, prompt: Text(placeholderURL))
                        .autocorrectionDisabled()
                    Text(urlNote)
                        .settingsNote(tone: urlError == nil ? .plain : .warning)
                    keyRows
                }
                Section("Models") {
                    HStack {
                        Button(checking ? "Checking…" : "Check Connection") { checkConnection() }
                            .disabled(checking || urlError != nil)
                        if checking { ProgressView().controlSize(.small) }
                    }
                    if let checkMessage {
                        Text(checkMessage).settingsNote(tone: checkFailed ? .warning : .plain)
                    }
                    if !listed.isEmpty {
                        listedModels
                    }
                    HStack {
                        TextField("Model ID", text: $newModel, prompt: Text("Add a model by its ID"))
                            .autocorrectionDisabled()
                            .onSubmit(addTypedModel)
                        Button("Add", action: addTypedModel)
                            .disabled(!RemoteModelID.isValidModel(newModel.trimmingCharacters(in: .whitespaces)))
                    }
                    if draft.provider.models.isEmpty {
                        Text("Pick the models to show in the model menu.").settingsNote()
                    }
                    ForEach(draft.provider.models, id: \.self) { name in
                        HStack {
                            Text(name).textSelection(.enabled)
                            Spacer()
                            Button("Remove") { draft.provider.models.removeAll { $0 == name } }
                                .accessibilityLabel("Remove \(name)")
                        }
                    }
                }
                Section("Background API") {
                    Toggle("Serve this provider's models from the Background API",
                           isOn: $draft.provider.servesBackgroundAPI)
                    Text("Apps that use TUFF's Background API can then ask for these models by name, such as \(sampleModelName). The Background API runs without TUFF open, so while this is on TUFF keeps a copy of the key in a file in its Application Support folder that only your account can read. The copy is deleted when you turn this off, remove the provider, or turn off the Background API.")
                        .settingsNote()
                }
            }
            .formStyle(TUFFFormStyle())
            .scrollContentBackground(.hidden)
            HStack {
                if let saveError {
                    Text(saveError).appFont(.caption).foregroundStyle(TUFFMacTheme.accentTextColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Save", action: save)
                    .buttonStyle(.tuffProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(urlError != nil || draft.provider.name.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            .padding(20)
        }
        .frame(width: 600, height: 640)
        .presentationBackground(TUFFDesign.cardColor)
        .onDisappear { checkTask?.cancel() }
    }

    @ViewBuilder private var keyRows: some View {
        SecureField("API key", text: $typedKey,
                    prompt: Text(hasSavedKey && !removesKey ? "Saved in your Keychain. Type to replace it."
                                 : draft.provider.kind.requiresKey ? "Required" : "Optional"))
            .textContentType(.password)
            .onChange(of: typedKey) { if !typedKey.isEmpty { removesKey = false } }
        if hasSavedKey {
            Toggle("Remove the saved key", isOn: $removesKey)
                .disabled(!typedKey.isEmpty || draft.provider.kind.requiresKey)
        }
        if !draft.isNew, !hasSavedKey, store.keyPresence[draft.provider.id] == true {
            Text("The base URL now points to a different server, so the saved key will not be sent to it. Enter the key again to use one.")
                .settingsNote(tone: .warning)
        }
    }

    private var listedModels: some View {
        VStack(alignment: .leading, spacing: 4) {
            ScrollView {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(listed) { item in
                        Toggle(isOn: Binding(
                            get: { draft.provider.models.contains(item.id) },
                            set: { on in
                                if on { if !draft.provider.models.contains(item.id) { draft.provider.models.append(item.id) } }
                                else { draft.provider.models.removeAll { $0 == item.id } }
                            })) {
                            Text(item.displayName.map { "\($0) (\(item.id))" } ?? item.id)
                                .lineLimit(1)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 180)
        }
    }

    private var placeholderURL: String {
        draft.provider.kind == .anthropic ? "https://api.anthropic.com" : "https://example.com/v1"
    }

    private var urlError: RemoteProviderEndpointError? {
        do { _ = try RemoteProviderEndpoint.validatedBaseURL(draft.provider.baseURL); return nil }
        catch let error as RemoteProviderEndpointError { return error }
        catch { return .unparseable }
    }

    private var urlNote: String {
        if let urlError { return urlError.description }
        return draft.provider.isOnThisMac
            ? "A server on this Mac. Requests to it stay on this Mac."
            : "Requests go to \(draft.provider.origin ?? "this server")."
    }

    private var sampleModelName: String {
        let id = draft.provider.id.isEmpty
            ? RemoteProvider.makeID(name: draft.provider.name, existing: Set(store.providers.map(\.id)))
            : draft.provider.id
        return RemoteModelID(providerID: id, modelID: draft.provider.models.first ?? "model").rawValue
    }

    private func addTypedModel() {
        let name = newModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard RemoteModelID.isValidModel(name) else { return }
        if !draft.provider.models.contains(name) { draft.provider.models.append(name) }
        newModel = ""
    }

    private func checkConnection() {
        checking = true
        checkMessage = nil
        let provider = draft.provider
        let key = typedKey
        checkTask?.cancel()
        checkTask = Task {
            defer { checking = false }
            do {
                let models = try await store.checkConnection(provider, typedKey: key)
                guard !Task.isCancelled else { return }
                listed = models
                checkFailed = false
                checkMessage = models.isEmpty
                    ? "Connected, but the provider listed no models. Add them by ID below."
                    : "Connected. \(models.count == 1 ? "1 model" : "\(models.count) models") available. Pick the ones to show."
            } catch is CancellationError {
            } catch {
                checkFailed = true
                checkMessage = (error as? RemoteProviderError)?.userMessage ?? error.localizedDescription
            }
        }
    }

    private func save() {
        let key: String? = !typedKey.isEmpty ? typedKey : removesKey ? "" : nil
        do {
            try store.save(draft.provider, key: key)
            dismiss()
        } catch {
            saveError = "\(error)"
        }
    }
}
