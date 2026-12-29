const API_BASE_URL = "http://127.0.0.1:8000";


let sessionId = null;
let isSending = false;


// --------------------------------------------------
// Elements
// --------------------------------------------------

const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const sendButton = document.getElementById("sendButton");

const chatMessages = document.getElementById("chatMessages");

const clearChatButton = document.getElementById(
    "clearChatButton"
);

const documentList = document.getElementById(
    "documentList"
);

const refreshDocumentsButton = document.getElementById(
    "refreshDocuments"
);

const uploadButton = document.getElementById(
    "uploadButton"
);

const fileInput = document.getElementById(
    "fileInput"
);

const errorMessage = document.getElementById(
    "errorMessage"
);

const healthText = document.getElementById(
    "healthText"
);

const statusDot = document.querySelector(
    ".status-dot"
);

const loginOverlay = document.getElementById(
    "loginOverlay"
);

const loginForm = document.getElementById(
    "loginForm"
);

const loginUsername = document.getElementById(
    "loginUsername"
);

const loginPassword = document.getElementById(
    "loginPassword"
);

const loginError = document.getElementById(
    "loginError"
);

const loginButton = document.getElementById(
    "loginButton"
);

const logoutButton = document.getElementById(
    "logoutButton"
);

const currentUser = document.getElementById(
    "currentUser"
);


// --------------------------------------------------
// Authentication
// --------------------------------------------------

// sessionStorage keeps the token only for this tab and
// clears it when the tab is closed.
const TOKEN_KEY = "rag_access_token";

function getToken() {
    try {
        return sessionStorage.getItem(TOKEN_KEY);
    } catch {
        return null;
    }
}

function setToken(token) {
    try {
        if (token) {
            sessionStorage.setItem(TOKEN_KEY, token);
        } else {
            sessionStorage.removeItem(TOKEN_KEY);
        }
    } catch {
        // Storage unavailable; the session lasts until reload.
    }
}

function showLogin() {
    setToken(null);

    sessionId = null;
    currentUser.textContent = "";
    documentList.innerHTML = "";

    loginPassword.value = "";
    loginError.classList.add("hidden");

    loginOverlay.classList.remove("hidden");
    loginUsername.focus();
}

function resetChat() {
    chatMessages.innerHTML = `
        <div class="welcome">
            <h2>
                Ask your knowledge base
            </h2>

            <p>
                Answers are generated from your
                indexed documents using hybrid
                retrieval and AI.
            </p>
        </div>
    `;
}

async function startSession() {
    loginOverlay.classList.add("hidden");

    try {
        const profile = await apiRequest("/auth/me");
        currentUser.textContent = profile.username;
    } catch {
        // apiRequest already returned to the login screen on 401.
    }

    await loadDocuments();

    questionInput.focus();
}

loginForm.addEventListener(
    "submit",
    async (event) => {
        event.preventDefault();

        loginError.classList.add("hidden");

        loginButton.disabled = true;
        loginButton.textContent = "Signing in...";

        try {
            const data = await apiRequest(
                "/auth/login",
                {
                    method: "POST",
                    headers: {
                        "Content-Type":
                            "application/json",
                    },
                    body: JSON.stringify({
                        username:
                            loginUsername.value.trim(),
                        password:
                            loginPassword.value,
                    }),
                }
            );

            setToken(data.access_token);

            loginPassword.value = "";

            resetChat();
            await startSession();

        } catch (error) {
            loginError.textContent = error.message;
            loginError.classList.remove("hidden");

        } finally {
            loginButton.disabled = false;
            loginButton.textContent = "Sign in";
        }
    }
);

logoutButton.addEventListener(
    "click",
    async () => {
        try {
            await apiRequest(
                "/auth/logout",
                { method: "POST" }
            );
        } catch {
            // Clear the local session even if revocation fails.
        }

        resetChat();
        showLogin();
    }
);


// --------------------------------------------------
// API helper
// --------------------------------------------------

// Sends a request with the login token and turns failures into errors.
async function apiFetch(
    endpoint,
    options = {}
) {
    const headers = new Headers(
        options.headers || {}
    );

    const token = getToken();

    if (token) {
        headers.set(
            "Authorization",
            `Bearer ${token}`
        );
    }

    const response = await fetch(
        `${API_BASE_URL}${endpoint}`,
        { ...options, headers }
    );

    // An expired or revoked token returns to the login screen.
    // Failed logins (/auth/login) show their own error instead.
    if (
        response.status === 401 &&
        endpoint !== "/auth/login"
    ) {
        resetChat();
        showLogin();

        throw new Error(
            "Your session has expired. Please sign in again."
        );
    }

    if (!response.ok) {
        let message = "Request failed.";

        try {
            const error = await response.json();

            message =
                error.detail ||
                message;
        } catch {
            // Ignore JSON parsing failure.
        }

        throw new Error(message);
    }

    return response;
}


async function apiRequest(
    endpoint,
    options = {}
) {
    const response = await apiFetch(endpoint, options);

    return response.json();
}


// Reads /chat/stream: one JSON object per line. Calls onStatus for each
// progress line and returns the final answer.
async function streamChat(payload, onStatus) {
    const response = await apiFetch("/chat/stream", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffered = "";

    while (true) {
        const { value, done } = await reader.read();

        if (done) {
            break;
        }

        buffered += decoder.decode(value, { stream: true });

        const lines = buffered.split("\n");
        buffered = lines.pop();

        for (const line of lines) {
            const event = JSON.parse(line);

            if (event.type === "status") {
                onStatus(event.message);
            } else if (event.type === "result") {
                return event.data;
            } else {
                throw new Error(event.detail || "Request failed.");
            }
        }
    }

    throw new Error("The connection closed before the answer arrived.");
}


// --------------------------------------------------
// Health
// --------------------------------------------------

async function checkHealth() {
    try {
        await apiRequest("/health");

        healthText.textContent = "Online";

        statusDot.classList.remove(
            "offline"
        );

        statusDot.classList.add(
            "online"
        );

    } catch {
        healthText.textContent = "Offline";

        statusDot.classList.remove(
            "online"
        );

        statusDot.classList.add(
            "offline"
        );
    }
}


// --------------------------------------------------
// Documents
// --------------------------------------------------

async function loadDocuments() {
    documentList.innerHTML = `
        <p class="muted">
            Loading documents...
        </p>
    `;

    try {
        const data = await apiRequest(
            "/documents"
        );

        renderDocuments(
            data.documents,
            data.names || {}
        );

    } catch (error) {
        documentList.innerHTML = `
            <p class="muted">
                Unable to load documents.
            </p>
        `;

        showError(error.message);
    }
}


function renderDocuments(documents, names = {}) {
    documentList.innerHTML = "";

    if (!documents.length) {
        documentList.innerHTML = `
            <p class="muted">
                No documents indexed.
            </p>
        `;

        return;
    }

    documents.forEach((source) => {

        const item = document.createElement(
            "div"
        );

        item.className = "document-item";


        const info = document.createElement(
            "div"
        );

        info.className = "document-info";


        const name = document.createElement(
            "span"
        );

        name.className = "document-name";

        const displayName =
            names[source] || getFileName(source);

        name.textContent = displayName;
        name.title = displayName;


        const path = document.createElement(
            "span"
        );

        path.className = "document-path";

        path.textContent = source;


        const deleteButton =
            document.createElement(
                "button"
            );

        deleteButton.className =
            "delete-document";

        deleteButton.textContent = "×";

        deleteButton.title =
            "Delete document";

        deleteButton.addEventListener(
            "click",
            () => deleteDocument(source, displayName)
        );


        // The stored path is an internal name; keep it as a tooltip only.
        path.title = source;

        info.appendChild(name);

        item.appendChild(info);
        item.appendChild(deleteButton);

        documentList.appendChild(item);
    });
}


function getFileName(source) {
    return source
        .replaceAll("\\", "/")
        .split("/")
        .pop();
}


// --------------------------------------------------
// Upload
// --------------------------------------------------

uploadButton.addEventListener(
    "click",
    () => {
        fileInput.click();
    }
);


fileInput.addEventListener(
    "change",
    async () => {

        const file =
            fileInput.files[0];

        if (!file) {
            return;
        }

        const formData =
            new FormData();

        formData.append(
            "file",
            file
        );

        uploadButton.disabled = true;
        uploadButton.textContent =
            "Uploading...";

        hideError();

        try {
            await apiRequest(
                "/documents",
                {
                    method: "POST",
                    body: formData,
                }
            );

            await loadDocuments();

        } catch (error) {
            showError(error.message);

        } finally {
            uploadButton.disabled = false;

            uploadButton.textContent =
                "+ Upload Document";

            fileInput.value = "";
        }
    }
);


// --------------------------------------------------
// Delete document
// --------------------------------------------------

async function deleteDocument(source, displayName) {
    const confirmed = window.confirm(
        `Delete ${displayName || getFileName(source)}?`
    );

    if (!confirmed) {
        return;
    }

    try {
        const query =
            new URLSearchParams({
                source: source,
            });

        await apiRequest(
            `/documents?${query}`,
            {
                method: "DELETE",
            }
        );

        await loadDocuments();

    } catch (error) {
        showError(error.message);
    }
}


// --------------------------------------------------
// Chat
// --------------------------------------------------

chatForm.addEventListener(
    "submit",
    async (event) => {

        event.preventDefault();

        if (isSending) {
            return;
        }

        const question =
            questionInput.value.trim();

        if (!question) {
            return;
        }

        hideWelcome();
        hideError();

        addMessage(
            "user",
            question
        );

        questionInput.value = "";

        setSending(true);

        const loadingElement =
            addLoadingMessage();

        try {

            const payload = {
                question: question,
            };

            if (sessionId) {
                payload.session_id =
                    sessionId;
            }

            const data = await streamChat(
                payload,
                (message) => {
                    loadingElement.querySelector(
                        ".message-content"
                    ).textContent = message;

                    scrollChatToBottom();
                }
            );

            sessionId =
                data.session_id;

            loadingElement.remove();

            addAssistantMessage(
                data.answer,
                data.sources,
                data.message_id
            );

        } catch (error) {

            loadingElement.remove();

            showError(
                error.message
            );

        } finally {

            setSending(false);

            questionInput.focus();
        }
    }
);


// --------------------------------------------------
// Messages
// --------------------------------------------------

function addMessage(
    role,
    content
) {
    const wrapper =
        document.createElement("div");

    wrapper.className =
        `message ${role}-message`;


    const label =
        document.createElement("div");

    label.className =
        "message-label";

    label.textContent =
        role === "user"
            ? "You"
            : "Assistant";


    const messageContent =
        document.createElement("div");

    messageContent.className =
        "message-content";

    messageContent.textContent =
        content;


    wrapper.appendChild(label);
    wrapper.appendChild(
        messageContent
    );

    chatMessages.appendChild(
        wrapper
    );

    scrollChatToBottom();

    return wrapper;
}


function addFeedbackButtons(
    wrapper,
    messageId
) {
    const bar =
        document.createElement("div");

    bar.className = "feedback";

    const status =
        document.createElement("span");

    status.className = "feedback-status";

    [
        ["up", "\u{1F44D}", "Good answer"],
        ["down", "\u{1F44E}", "Bad answer"],
    ].forEach(([rating, icon, label]) => {

        const button =
            document.createElement("button");

        button.type = "button";
        button.className = "feedback-button";
        button.textContent = icon;
        button.title = label;
        button.setAttribute(
            "aria-label",
            label
        );

        button.addEventListener(
            "click",
            async () => {
                try {
                    await apiRequest(
                        "/feedback",
                        {
                            method: "POST",
                            headers: {
                                "Content-Type":
                                    "application/json",
                            },
                            body: JSON.stringify({
                                message_id: messageId,
                                rating: rating,
                            }),
                        }
                    );

                    bar.querySelectorAll("button")
                        .forEach((b) =>
                            b.classList.remove("selected")
                        );

                    button.classList.add("selected");
                    status.textContent = "Thanks!";

                } catch (error) {
                    showError(error.message);
                }
            }
        );

        bar.appendChild(button);
    });

    bar.appendChild(status);
    wrapper.appendChild(bar);
}


function addAssistantMessage(
    answer,
    sources,
    messageId
) {
    const wrapper =
        addMessage(
            "assistant",
            answer
        );

    if (messageId) {
        addFeedbackButtons(
            wrapper,
            messageId
        );
    }

    if (
        !sources ||
        !sources.length
    ) {
        return;
    }

    const sourcesContainer =
        document.createElement("div");

    sourcesContainer.className =
        "sources";


    sources.forEach(
        (source, index) => {

            const card =
                createSourceCard(
                    source,
                    index + 1
                );

            sourcesContainer.appendChild(
                card
            );
        }
    );


    wrapper.appendChild(
        sourcesContainer
    );

    scrollChatToBottom();
}


function createSourceCard(
    source,
    number
) {
    const card =
        document.createElement("div");

    card.className =
        "source-card";


    const header =
        document.createElement(
            "button"
        );

    header.className =
        "source-header";


    const title =
        document.createElement(
            "span"
        );

    title.className =
        "source-title";

    title.textContent =
        `[Source ${number}] ${source.file_name}`;


    const score =
        document.createElement(
            "span"
        );

    score.className =
        "source-score";

    score.textContent =
        Number(
            source.relevance_score
        ).toFixed(3);


    const details =
        document.createElement(
            "div"
        );

    details.className =
        "source-details";


    const meta =
        document.createElement(
            "div"
        );

    meta.className =
        "source-meta";

    let pageText = "";

    if (
        source.page !== null &&
        source.page !== undefined
    ) {
        pageText =
            ` | Page ${source.page + 1}`;
    }

    meta.textContent =
        `${source.source}${pageText}`;


    const excerpt =
        document.createElement(
            "div"
        );

    excerpt.textContent =
        source.excerpt;


    details.appendChild(meta);
    details.appendChild(excerpt);

    header.appendChild(title);
    header.appendChild(score);

    header.addEventListener(
        "click",
        () => {
            details.classList.toggle(
                "open"
            );
        }
    );

    card.appendChild(header);
    card.appendChild(details);

    return card;
}


function addLoadingMessage() {
    const wrapper =
        document.createElement(
            "div"
        );

    wrapper.className =
        "message assistant-message";


    const label =
        document.createElement(
            "div"
        );

    label.className =
        "message-label";

    label.textContent =
        "Assistant";


    const content =
        document.createElement(
            "div"
        );

    content.className =
        "message-content typing";

    content.textContent =
        "Searching knowledge base...";


    wrapper.appendChild(label);
    wrapper.appendChild(content);

    chatMessages.appendChild(
        wrapper
    );

    scrollChatToBottom();

    return wrapper;
}


// --------------------------------------------------
// Clear conversation
// --------------------------------------------------

const deleteDataButton =
    document.getElementById(
        "deleteDataButton"
    );

deleteDataButton.addEventListener(
    "click",
    async () => {

        const confirmed = window.confirm(
            "Delete ALL of your documents, chats and feedback? " +
            "This cannot be undone."
        );

        if (!confirmed) {
            return;
        }

        hideError();

        try {
            await apiRequest(
                "/account/data?confirm=true",
                {
                    method: "DELETE",
                }
            );

            sessionId = null;
            resetChat();
            await loadDocuments();

        } catch (error) {
            showError(error.message);
        }
    }
);


clearChatButton.addEventListener(
    "click",
    async () => {

        hideError();

        if (sessionId) {
            try {
                await apiRequest(
                    `/sessions/${sessionId}`,
                    {
                        method: "DELETE",
                    }
                );

            } catch (error) {
                showError(
                    error.message
                );

                return;
            }
        }

        sessionId = null;

        resetChat();
    }
);


// --------------------------------------------------
// Helpers
// --------------------------------------------------

function setSending(sending) {
    isSending = sending;

    sendButton.disabled =
        sending;

    questionInput.disabled =
        sending;

    sendButton.textContent =
        sending
            ? "Thinking..."
            : "Send";
}


function hideWelcome() {
    const welcome =
        document.querySelector(
            ".welcome"
        );

    if (welcome) {
        welcome.remove();
    }
}


function scrollChatToBottom() {
    chatMessages.scrollTop =
        chatMessages.scrollHeight;
}


function showError(message) {
    errorMessage.textContent =
        message;

    errorMessage.classList.remove(
        "hidden"
    );
}


function hideError() {
    errorMessage.classList.add(
        "hidden"
    );
}


// Enter sends.
// Shift + Enter creates a new line.

questionInput.addEventListener(
    "keydown",
    (event) => {

        if (
            event.key === "Enter" &&
            !event.shiftKey
        ) {
            event.preventDefault();

            chatForm.requestSubmit();
        }
    }
);


// Auto-resize textarea

questionInput.addEventListener(
    "input",
    () => {

        questionInput.style.height =
            "auto";

        questionInput.style.height =
            `${questionInput.scrollHeight}px`;
    }
);


// --------------------------------------------------
// Initialization
// --------------------------------------------------

refreshDocumentsButton.addEventListener(
    "click",
    loadDocuments
);


const HEALTH_CHECK_INTERVAL_MS = 30000;


async function initialize() {
    await checkHealth();

    // Keep the status dot current, so a server restart does not leave
    // a stale "Offline" until the page is reloaded.
    setInterval(() => {
        if (!document.hidden) {
            checkHealth();
        }
    }, HEALTH_CHECK_INTERVAL_MS);

    document.addEventListener("visibilitychange", () => {
        if (!document.hidden) {
            checkHealth();
        }
    });

    if (getToken()) {
        await startSession();
    } else {
        showLogin();
    }
}


initialize();