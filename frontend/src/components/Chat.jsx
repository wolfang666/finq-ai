/**
 * Chat.jsx
 *
 * Reusable chat component. Messages live in global shared state (passed as props),
 * so they survive navigation between Main and Watchlist pages.
 *
 * Props:
 *   ticker    — ticker string shown in header (enables the input)
 *   context   — analysis/watchlist context object passed to the API
 *   messages  — current message array from shared state
 *   onAppend  — dispatch callback to append a new message to shared state
 *   endpoint  — API endpoint (default "/api/chat")
 *   label     — section title label
 */

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { normalizeMarkdown } from "../utils/markdown";

async function readJsonResponse(response) {
  const text = await response.text();
  let data = null;

  if (text.trim()) {
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error(
        `Chat API returned non-JSON (${response.status}).`
      );
    }
  }

  if (!response.ok) {
    throw new Error(
      data?.detail ||
      data?.error ||
      `Chat API failed with HTTP ${response.status}.`
    );
  }

  if (data === null) {
    throw new Error("Chat API returned an empty response.");
  }

  return data;
}

export default function Chat({
  ticker,
  context,
  messages,
  onAppend,
  endpoint = "/api/chat",
  label = "ASK ABOUT THIS ANALYSIS",
}) {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);

  const bodyRef = useRef(null);

  useEffect(() => {
    if (bodyRef.current) {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [messages, loading]);

  async function ask() {
    const q = question.trim();

    if (!q || loading || !ticker) return;

    setQuestion("");

    const history = messages;

    // Immediately show user message
    onAppend({
      role: "user",
      content: q,
    });

    setLoading(true);

    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: q,
          ticker,
          context,
          history,
        }),
      });

      const data = await readJsonResponse(response);

      onAppend({
        role: "assistant",
        content: data.answer,
      });
    } catch (error) {
      onAppend({
        role: "assistant",
        content: `Error: ${error.message}`,
      });
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="panel chat">
      <div className="section-title">
        <span>{label}</span>

        {ticker && <small>{ticker} · LIVE</small>}
      </div>

      <div className="chat-body" ref={bodyRef}>
        {!messages.length && (
          <div className="empty-chat">
            <div>✦</div>

            <p>
              Start a conversation
              <br />
              about this analysis
            </p>

            {!ticker && (
              <small>Run an analysis first.</small>
            )}
          </div>
        )}

        {messages.map((message, index) => (
          <div
            className={`message ${message.role}`}
            key={index}
          >
            <label>
              {message.role === "user"
                ? "YOU"
                : "FINQ·AI"}
            </label>

            {message.role === "assistant" ? (
              <div className="chat-message-markdown">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {normalizeMarkdown(message.content)}
                </ReactMarkdown>
              </div>
            ) : (
              <p>{message.content}</p>
            )}
          </div>
        ))}

        {loading && (
          <div className="typing">
            FINQ·AI is thinking…
          </div>
        )}
      </div>

      <div className="chat-input">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              ask();
            }
          }}
          placeholder="Ask about this analysis…"
          disabled={!ticker}
        />

        <button
          onClick={ask}
          disabled={loading || !ticker}
        >
          Ask ↗
        </button>
      </div>
    </section>
  );
}