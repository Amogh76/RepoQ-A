"use client";

import React, { useEffect, useRef, useState } from "react";

// --- UI helpers ---
function Spinner() {
  return (
    <span
      aria-label="loading"
      className="inline-flex items-center gap-2 text-xs opacity-70"
    >
      <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-gray-500" />
      <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-gray-500 [animation-delay:150ms]" />
      <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-gray-500 [animation-delay:300ms]" />
    </span>
  );
}

/** Render the “Sources:\n#1 → file:start-end” message as chips */
function SourceChips({ content }: { content: string }) {
  const lines = content.split("\n");
  const items = lines.slice(1).map((l) => l.trim()).filter(Boolean);
  return (
    <div className="flex flex-wrap gap-2">
      {items.map((it, i) => (
        <span
          key={i}
          title={it}
          className="inline-flex items-center gap-1 rounded-full border px-2 py-1 text-xs bg-white"
        >
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-gray-400" />
          {it}
        </span>
      ))}
    </div>
  );
}

/** Chat bubble with role-based styling. Also prettifies source lists. */
function MessageBubble({
  role,
  content,
}: {
  role: "user" | "assistant";
  content: string;
}) {
  const isSources = role === "assistant" && content.startsWith("Sources:\n");
  const bubbleClasses =
    role === "user" ? "bg-black text-white" : "bg-gray-100 text-gray-900";
  const alignClasses = role === "user" ? "justify-end" : "justify-start";
  return (
    <div className={`flex ${alignClasses}`}>
      <div className={`max-w-[80%] rounded-2xl px-4 py-3 ${bubbleClasses}`}>
        <div className="text-[10px] uppercase tracking-wide opacity-60 mb-1">
          {role}
        </div>
        {isSources ? (
          <SourceChips content={content} />
        ) : (
          <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed">
            {content}
          </pre>
        )}
      </div>
    </div>
  );
}

/* ---------- Browser polyfill for Node-ish globals (typed, no readonly) ---------- */
if (typeof window !== "undefined") {
  const nodeEnv =
    typeof process !== "undefined" && typeof process.env?.NODE_ENV === "string"
      ? process.env.NODE_ENV
      : "production";
  // make sure window.process.env exists and is writable
  const w = window as unknown as { process?: { env?: Record<string, string> } };
  if (!w.process) w.process = {};
  if (!w.process.env) w.process.env = {};
  if (!("NODE_ENV" in w.process.env)) w.process.env.NODE_ENV = nodeEnv;
  // some libs check global
  (window as Window).global ??= (window as unknown as Window & typeof globalThis);
}

/* ---------- Types (minimal) ---------- */
interface Chunk {
  id: string;
  file: string;
  start: number;
  end: number;
  text: string;
  embedding: number[];
}

interface IndexFile {
  repo: string;
  createdAt: string;
  chunks: Chunk[];
}

type EmbeddingOpts = { pooling: "mean"; normalize: boolean };
type EmbeddingResult = { data: Float32Array };
type Embedder = (input: string, opts: EmbeddingOpts) => Promise<EmbeddingResult>;

type GenOpts = { max_new_tokens: number; temperature: number };
type GenItem = { generated_text: string };
type GeneratorFn = (input: string, opts: GenOpts) => Promise<GenItem[]>;

/* ---------- Utils ---------- */
function cosineSim(a: number[], b: number[]) {
  let dot = 0,
    na = 0,
    nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb) || 1;
  return dot / denom;
}

// Shared type for the pipeline function
type PipelineFn = (task: string, model: string, opts?: unknown) => Promise<unknown>;

// Minimal shape of the CDN module (what we actually use)
type CDNModule = { pipeline?: PipelineFn; default?: { pipeline?: PipelineFn } };

// Type guard
const isPipeline = (v: unknown): v is PipelineFn => typeof v === "function";

/* ---------- Helpers for question/subjectivity & blanket messages ---------- */
function isLikelyQuestion(q: string) {
  const s = q.trim();
  if (!s) return false;
  if (/[?]$/.test(s)) return true;
  const starters = [
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "which",
    "can",
    "could",
    "should",
    "do",
    "does",
    "did",
    "is",
    "are",
    "was",
    "were",
    "will",
    "would",
    "may",
    "might",
  ];
  return starters.some((w) => s.toLowerCase().startsWith(w + " "));
}

// Treat "explain/describe ..." as valid repo questions
function isExplainLike(q: string) {
  const s = q.trim().toLowerCase();
  return s.startsWith("explain ") || s.startsWith("describe ");
}

// Keep subjective VERY strict to avoid false positives
function isLikelySubjective(q: string) {
  const s = q.toLowerCase();
  const subjectiveHints = [
    "favorite",
    "least favorite",
    "should i",
    "should we",
    "is it okay if",
    "i think",
    "i feel",
    "i prefer",
  ];
  return subjectiveHints.some((h) => s.includes(h));
}

const BLANKET_NOT_QUESTION =
  "I work best with concrete, repo-specific questions. For example:\n" +
  "• “Where is the index generated and how do I rebuild it?”\n" +
  "• “How are embeddings computed and normalized?”\n" +
  "• “Which file sets the model IDs and can I change them?”";

const BLANKET_SUBJECTIVE =
  "I don’t take positions on subjective preferences. I can help by pointing to facts in this repo. " +
  "Try asking a specific, answerable question (what/where/how/why) and I’ll cite the relevant files.";

/* ---------- Pipelines loader ---------- */
export async function loadPipeline(): Promise<PipelineFn> {
  // 1) Try local npm package first
  try {
    const mod = (await import("@xenova/transformers")) as { pipeline?: PipelineFn };
    if (isPipeline(mod.pipeline)) return mod.pipeline;
    throw new Error("pipeline missing from local package");
  } catch (err) {
    console.warn("Local @xenova/transformers import failed:", err);
  }

  // 2) CDN ESM fallback (dynamic import) — avoid URL in types
  const cdn = (await import(
    /* webpackIgnore: true */
    // @ts-expect-error Remote ESM path; runtime is fine
    "https://cdn.jsdelivr.net/npm/@xenova/transformers/dist/transformers.min.js"
  )) as CDNModule;

  const pip = cdn.pipeline ?? cdn.default?.pipeline;
  if (isPipeline(pip)) return pip;
  throw new Error("CDN transformers pipeline not found");
}

export default function RepoChat() {
  const [status, setStatus] = useState<string>(
    "Loading models… (first run can take a minute)"
  );
  const [ready, setReady] = useState(false);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<
    { role: "user" | "assistant"; content: string }[]
  >([]);
  const [topK, setTopK] = useState(8); // default 8 for better coverage
  const [index, setIndex] = useState<IndexFile | null>(null);
  const [busy, setBusy] = useState(false);
  const [lastQuestion, setLastQuestion] = useState<string | null>(null);

  // Pipelines (cached in refs)
  const embedderRef = useRef<Embedder | null>(null);
  const generatorRef = useRef<GeneratorFn | null>(null);

  // add near your other refs/state inside RepoChat()
  const listEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  // Load prebuilt index (/index.json)
  useEffect(() => {
    (async () => {
      try {
        const res = await fetch("/index.json", { cache: "force-cache" });
        if (!res.ok) throw new Error(`Failed to load index.json: ${res.status}`);
        const data = (await res.json()) as IndexFile;
        setIndex(data);
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : String(e);
        console.error("index.json load error:", msg);
        setStatus(
          "Could not load /index.json. Did you generate and add it to public/?"
        );
      }
    })();
  }, []);

  // Initialize Transformers.js (client-only, dynamic, with CDN fallback)
  useEffect(() => {
    (async () => {
      try {
        setStatus("Loading embedding model (Xenova/all-MiniLM-L6-v2)…");
        const pipeline = await loadPipeline();
        const embedder = (await pipeline(
          "feature-extraction",
          "Xenova/all-MiniLM-L6-v2",
          { quantized: true }
        )) as unknown as Embedder;
        embedderRef.current = embedder;

        setStatus("Loading generator model (Xenova/LaMini-Flan-T5-248M)…");
        const generator = (await pipeline(
          "text2text-generation",
          "Xenova/LaMini-Flan-T5-248M",
          { quantized: true }
        )) as unknown as GeneratorFn;
        generatorRef.current = generator;

        setReady(true);
        setStatus("Models ready. Ask me about the repo!");
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : String(e);
        console.error("model init error:", msg);
        setStatus(`Model load failed: ${msg}`);
      }
    })();
  }, []);

  // Follow-up resolver (no generator calls)
  function buildResolvedQuery(raw: string, lastQ: string | null) {
    const s = raw.trim();
    const lower = s.toLowerCase();

    // Special handler: "what was the last question I asked"
    if (/^what\s+was\s+the\s+last\s+question\s+i\s+asked\??$/i.test(lower)) {
      return { action: "echo_last_question" as const };
    }

    const isQ = isLikelyQuestion(s) || isExplainLike(s);
    const subjective = isLikelySubjective(s);

    if (!isQ) return { action: "blanket_not_question" as const };
    if (subjective) return { action: "blanket_subjective" as const };

    const deictic = /\b(that|this|it|they|those|these|there|here)\b/i.test(s);
    if (deictic && lastQ) {
      return {
        action: "ok" as const,
        questionForEmbed: `${lastQ}\n\nFollow-up: ${s}`,
        displayProlog: `Follow-up to: ${lastQ}\n\n`,
      };
    }

    return { action: "ok" as const, questionForEmbed: s, displayProlog: "" };
  }

  const ask = async () => {
    if (
      !ready ||
      !index ||
      !embedderRef.current ||
      !generatorRef.current ||
      !question.trim()
    )
      return;

    setBusy(true);
    const raw = question.trim();
    setQuestion("");
    setMessages((m) => [...m, { role: "user", content: raw }]);

    try {
      // Resolve follow-up / blankets
      const resolved = buildResolvedQuery(raw, lastQuestion);

      if (resolved.action === "echo_last_question") {
        const reply = lastQuestion
          ? `Your last question was:\n\n${lastQuestion}`
          : "I don't have a previous question yet.";
        setMessages((m) => [...m, { role: "assistant", content: reply }]);
        return;
      }

      if (resolved.action === "blanket_not_question") {
        setMessages((m) => [
          ...m,
          { role: "assistant", content: BLANKET_NOT_QUESTION },
        ]);
        return;
      }

      if (resolved.action === "blanket_subjective") {
        setMessages((m) => [
          ...m,
          { role: "assistant", content: BLANKET_SUBJECTIVE },
        ]);
        return;
      }

      const q = resolved.questionForEmbed;

      // 1) Embed the question
      const qEmbTensor = await embedderRef.current(q, {
        pooling: "mean",
        normalize: true,
      });
      const qEmb = Array.from(qEmbTensor.data);

      // 2) Retrieve topK chunks
      const scored = index.chunks.map((c) => ({
        chunk: c,
        score: cosineSim(qEmb, c.embedding),
      }));
      scored.sort((a, b) => b.score - a.score);
      const top = scored.slice(0, topK);

      // 3) Build context
      const context = top
        .map(
          ({ chunk, score }, i) =>
            `[[#${i + 1} | ${chunk.file}:${chunk.start}-${chunk.end} | score=${score.toFixed(
              3
            )}]]\n${chunk.text}`
        )
        .join("\n\n---\n\n");

      // 4) Generate
      const prompt = `You are a helpful codebase assistant. Answer the user's question using ONLY the context below. If the answer isn't in the context, say you don't know and suggest a file to check.
${resolved.displayProlog ?? ""}QUESTION: ${q}
CONTEXT: ${context}
FINAL ANSWER:`;

      const out = await generatorRef.current(prompt, {
        max_new_tokens: 256,
        temperature: 0.3,
      });
      const answer = out?.[0]?.generated_text ?? "I couldn't generate an answer.";

      // Save last concrete question so future follow-ups can refer to it
      setLastQuestion(q);
      setMessages((m) => [
        ...m,
        { role: "assistant", content: answer },
        {
          role: "assistant",
          content:
            "Sources:\n" +
            top
              .map(
                (t, i) =>
                  `#${i + 1} → ${t.chunk.file}:${t.chunk.start}-${t.chunk.end}`
              )
              .join("\n"),
        },
      ]);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      console.error("ask error:", msg);
      setMessages((m) => [...m, { role: "assistant", content: `Error: ${msg}` }]);
    } finally {
      setBusy(false);
    }
  };

  const disabled = !ready || !index || busy;

  return (
    <div className="min-h-screen w-full bg-gray-50 text-gray-900">
      {/* Header / status */}
      <header className="mx-auto max-w-3xl px-6 pt-6 pb-3">
        <h1 className="text-3xl font-bold">RepoCHAT Q&A</h1>
        <p className="text-sm opacity-80 mt-1">
          {status}{" "}
          {index && (
            <>
              <br />
              Indexed repo: <span className="font-mono">{index.repo}</span> •{" "}
              {new Date(index.createdAt).toLocaleString()}
            </>
          )}
        </p>

        {/* Controls */}
        <div className="mt-3 flex items-center gap-3">
          <label className="text-sm opacity-80 flex items-center gap-2">
            Top-K
            <input
              type="range"
              min={3}
              max={10}
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value))}
              aria-label="Top K"
            />
            <span className="font-mono">{topK}</span>
          </label>
          {busy && (
            <div className="ml-auto">
              <Spinner />
            </div>
          )}
        </div>
      </header>

      {/* Chat area */}
      <main className="mx-auto max-w-3xl px-2 sm:px-4">
        <div
          className="h-[calc(100vh-260px)] sm:h-[calc(100vh-240px)] overflow-y-auto rounded-2xl border bg-white p-3 sm:p-4"
          role="log"
          aria-live="polite"
          aria-busy={busy}
        >
          <div className="flex flex-col gap-3">
            {messages.map((m, i) => (
              <MessageBubble key={i} role={m.role} content={m.content} />
            ))}
            {busy && (
              <div className="flex justify-start">
                <div className="rounded-2xl px-4 py-3 bg-gray-100 text-gray-900">
                  <div className="text-[10px] uppercase tracking-wide opacity-60 mb-1">
                    assistant
                  </div>
                  <div className="py-1">
                    <Spinner />
                  </div>
                </div>
              </div>
            )}
            <div ref={listEndRef} />
          </div>

          {/* “How it works” moved inside for easy reference on empty chats */}
          <details className="mt-4">
  <summary className="cursor-pointer text-sm opacity-80">How it works</summary>
  <div className="text-sm mt-2 space-y-3">
    <ol className="list-decimal pl-5 space-y-1">
      <li>
        An index (<code>public/index.json</code>) of the repo is precomputed by splitting files
        into chunks and attaching embeddings for semantic search.
      </li>
      <li>
        In your browser, your question is embedded, similar chunks are retrieved
        with cosine similarity, and a small local model tries to generate an answer
        from those chunks.
      </li>
      <li>
        Everything runs client-side via WebGPU/CPU — no server, no API keys, and no paid services.
      </li>
    </ol>
    <p className="text-xs mt-3 opacity-75">
      <strong>Note:</strong> This is a lightweight demo. Small in-browser models can miss context
      or give weak answers, especially for vague questions. For best results, ask specific
      “what/where/how” questions about this repo.
    </p>
  </div>
</details>

        </div>
      </main>

      {/* Sticky composer */}
      <footer className="sticky bottom-0 left-0 right-0 border-t bg-gray-50/95 backdrop-blur">
        <div className="mx-auto max-w-3xl px-4 py-3">
          <div className="flex items-center gap-2">
            <input
              className="flex-1 rounded-xl border p-3 focus:outline-none focus:ring"
              placeholder="Ask something about the repo…"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && !disabled && ask()}
              disabled={disabled}
              aria-label="Message"
            />
            <button
              onClick={ask}
              disabled={disabled}
              className="rounded-xl px-4 py-3 bg-black text-white disabled:opacity-50"
              aria-label="Send"
            >
              {busy ? "Thinking…" : "Ask"}
            </button>
          </div>
          <p className="mt-1 text-[11px] opacity-60">
            Tip: Ask concrete repo questions. Subjective prompts get a neutral
            guidance reply.
          </p>
        </div>
      </footer>
    </div>
  );
}
