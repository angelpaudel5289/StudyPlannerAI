import { useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

const API_BASE_URL = "http://localhost:8000";

const ACCEPTED_EXTENSIONS = [".pdf", ".docx", ".pptx"];
const ACCEPTED_FILE_INPUT = [
  ".pdf",
  ".docx",
  ".pptx",
  "application/pdf",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "application/vnd.openxmlformats-officedocument.presentationml.presentation",
].join(",");

export default function StudyPlannerPage() {
  const [input, setInput] = useState("");
  const [plan, setPlan] = useState(null);
  const [sources, setSources] = useState([]);
  const [activeSourceId, setActiveSourceId] = useState(null);
  const [modText, setModText] = useState("");
  const [files, setFiles] = useState([]);

  const fileInputRef = useRef(null);

  const hasPlan = useMemo(() => {
    const trimmed = (plan || "").trim();
    if (!trimmed) return false;

    const nonPlanPrefixes = [
      "Searching documents and generating plan...",
      "Uploading files...",
      "Files uploaded. Generating plan...",
      "We couldn't upload your files.",
      "We couldn't generate your study plan.",
      "We couldn't connect to the StudyPlanner server.",
      "Those files are too large to upload right now.",
      "One or more files are not in a supported format.",
      "Some information was missing or invalid.",
      "The service is busy at the moment.",
      "Server connection failed.",
      "Error:",
      "Upload failed:",
    ];

    if (nonPlanPrefixes.some((prefix) => trimmed.startsWith(prefix))) {
      return false;
    }

    return !trimmed.includes("[Error:") && !trimmed.includes("[Update unavailable:");
  }, [plan]);

  // One session_id per browser session (persisted across refresh via localStorage)
  const [sessionId] = useState(() => {
    const key = "studyplanner_session_id";
    const existing = localStorage.getItem(key);
    if (existing) return existing;
    const newId =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `sess_${Date.now()}_${Math.random().toString(16).slice(2)}`;
    localStorage.setItem(key, newId);
    return newId;
  });

  /* FILE UPLOAD LOGIC */

  const openFilePicker = () => {
    fileInputRef.current?.click();
  };

  const onFilesSelected = (e) => {
    const selected = Array.from(e.target.files || []);
    if (selected.length === 0) return;

    const validFiles = selected.filter((file) => {
      const loweredName = file.name.toLowerCase();
      return ACCEPTED_EXTENSIONS.some((ext) => loweredName.endsWith(ext));
    });

    if (validFiles.length !== selected.length) {
      setPlan("One or more files are not in a supported format. Please upload PDF, DOCX, or PPTX files.");
    }

    if (validFiles.length === 0) {
      e.target.value = "";
      return;
    }

    setFiles((prev) => {
      const combined = [...prev, ...validFiles];
      const map = new Map();
      combined.forEach((file) => map.set(`${file.name}-${file.size}`, file));
      return Array.from(map.values());
    });

    e.target.value = "";
  };

  const removeFile = (key) => {
    setFiles((prev) => prev.filter((f) => `${f.name}-${f.size}` !== key));
  };

  const formatSize = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    const kb = bytes / 1024;
    if (kb < 1024) return `${kb.toFixed(1)} KB`;
    const mb = kb / 1024;
    return `${mb.toFixed(1)} MB`;
  };

  const getFriendlyErrorMessage = ({ stage, status, detail }) => {
    const message = (detail || "").toString().toLowerCase();

    if (status === 413 || message.includes("too large")) {
      return "Those files are too large to upload right now. Try fewer files or smaller documents.";
    }
    if (status === 415 || message.includes("unsupported")) {
      return "One or more files are not in a supported format. Please upload PDF, DOCX, or PPTX files.";
    }
    if (status === 422 || message.includes("validation")) {
      return "Some information was missing or invalid. Please review your input and try again.";
    }
    if (status === 429 || message.includes("rate limit")) {
      return "The service is busy at the moment. Please wait a bit and try again.";
    }
    if (status >= 500 || message.includes("timeout") || message.includes("timed out")) {
      return stage === "upload"
        ? "We couldn't finish uploading your files right now. Please try again in a moment."
        : "We couldn't generate your study plan right now. Please try again in a moment.";
    }
    if (stage === "upload") return "We couldn't upload your files. Please check them and try again.";
    if (stage === "modify") return "We couldn't update your study plan right now. Please try your request again.";
    return "We couldn't generate your study plan. Please try again.";
  };

  const readErrorPayload = async (response) => {
    try {
      const data = await response.json();
      return data?.detail || data?.error || "";
    } catch {
      return "";
    }
  };

  const uploadSelectedFiles = async (courseHint) => {
    if (files.length === 0) return { ok: true, uploaded: false };

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));
    formData.append("session_id", sessionId);
    formData.append("course_hint", courseHint);

    const uploadRes = await fetch(`${API_BASE_URL}/upload`, {
      method: "POST",
      body: formData,
    });

    if (!uploadRes.ok) {
      const detail = await readErrorPayload(uploadRes);
      return {
        ok: false,
        message: getFriendlyErrorMessage({ stage: "upload", status: uploadRes.status, detail }),
      };
    }

    return { ok: true, uploaded: true };
  };

  const scrollToSource = (id) => {
    const numericId = Number(id);
    setActiveSourceId(numericId);

    const el = document.getElementById(`source-${numericId}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const buildSourceHref = (fileUrl) => {
    if (!fileUrl) return null;
    if (fileUrl.startsWith("http://") || fileUrl.startsWith("https://")) {
      return fileUrl;
    }
    return `${API_BASE_URL}${fileUrl}`;
  };

  const renderPlanWithClickableCitations = (text) => {
    if (!text) return null;

    const processedText = text.replace(/\[(\d+)\]/g, "[[$1]](#source-$1)");

    return (
      <div className="prose prose-slate max-w-none prose-h1:text-2xl prose-h1:font-bold prose-h1:text-slate-900 prose-h1:mb-4 prose-h2:text-xl prose-h2:font-bold prose-h2:text-slate-800 prose-h2:mt-6 prose-h2:mb-2 prose-h3:text-base prose-h3:font-semibold prose-h3:text-slate-700 prose-h3:mt-4 prose-h3:mb-1 prose-ul:pl-6 prose-ol:pl-6 prose-li:my-0.5">
        <ReactMarkdown
          components={{
            a: ({ href, children }) => {
              const match = href?.match(/^#source-(\d+)$/);
              if (match) {
                const id = Number(match[1]);
                return (
                  <button
                    type="button"
                    onClick={() => scrollToSource(id)}
                    className="mx-0.5 inline-flex items-center rounded bg-slate-100 px-1.5 py-0.5 text-xs font-semibold text-slate-700 hover:bg-slate-200"
                  >
                    {children}
                  </button>
                );
              }
              return <a href={href}>{children}</a>;
            },
          }}
        >
          {processedText}
        </ReactMarkdown>
      </div>
    );
  };

  const handleGenerate = async () => {
    const trimmed = input.trim();
    if (!trimmed) return;

    setPlan("Searching documents and generating plan...");
    setSources([]);
    setActiveSourceId(null);

    try {
      if (files.length > 0) {
        setPlan("Uploading files...");
        const uploadResult = await uploadSelectedFiles(trimmed);
        if (!uploadResult.ok) {
          setPlan(uploadResult.message);
          return;
        }
        setPlan("Files uploaded. Generating plan...");
      }

      const response = await fetch(`${API_BASE_URL}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: trimmed, session_id: sessionId }),
      });

      const data = await response.json();

      if (!response.ok) {
        setPlan(getFriendlyErrorMessage({ stage: "generate", status: response.status, detail: data.detail || data.error || "" }));
        setSources([]);
        return;
      }
      setPlan(data.plan || "We couldn't generate a study plan from that request. Please try again.");
      setSources(data.sources || []);
    } catch (err) {
      setPlan("We couldn't connect to the StudyPlanner server. Please make sure the backend is running and try again.");
      setSources([]);
    }
  };

  const handleResetConversation = async () => {
    try {
      await fetch(`${API_BASE_URL}/reset_session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
    } catch {
      // If backend isn't reachable, still clear local UI state.
    } finally {
      setPlan(null);
      setInput("");
      setModText("");
    }
  };

  /* MODIFY PLAN */

  const handleSendModification = async () => {
    const req = modText.trim();
    if (!req || !hasPlan) return;

    const originalPlan = plan;
    setPlan((prev) => `${prev}\n\n(Modifying...)`);
    setModText("");

    try {
      if (files.length > 0) {
        setPlan(originalPlan + "\n\n(Uploading files before updating your plan...)");
        const uploadResult = await uploadSelectedFiles(req);
        if (!uploadResult.ok) {
          setPlan(originalPlan + "\n\n[Update unavailable: " + uploadResult.message + "]");
          return;
        }
        setPlan(originalPlan + "\n\n(Files uploaded. Updating your plan...)");
      }

      const response = await fetch(`${API_BASE_URL}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: req, session_id: sessionId }),
      });

      const data = await response.json();
      if (!response.ok) {
        setPlan(originalPlan + "\n\n[Update unavailable: " + getFriendlyErrorMessage({ stage: "modify", status: response.status, detail: data.detail || data.error || "" }) + "]");
        return;
      }
      setPlan(data.plan || originalPlan + "\n\n[Update unavailable: We couldn't update the study plan right now. Please try again.]");
      setSources(data.sources || []);
      setActiveSourceId(null);
    } catch (err) {
      setPlan(originalPlan + "\n\n[Update unavailable: We couldn't reach the StudyPlanner server. Please try again.]");
    }
  };

  /* DOWNLOAD PLAN */

  const handleDownload = () => {
    if (!hasPlan) return;

    const blob = new Blob([plan], {
      type: "text/plain;charset=utf-8",
    });

    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "StudyPlanner_Plan.txt";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-zinc-100 px-10 py-8">
      <div className="mb-10 flex items-center gap-4">
        <div className="flex h-14 w-14 items-center justify-center rounded-lg border-2 border-zinc-800 text-xl">
          ✨
        </div>
        <div className="flex items-center justify-between w-full gap-4">
          <h1 className="text-4xl font-semibold">
            StudyPlanner
          </h1>
          <button
            onClick={handleResetConversation}
            className="border border-zinc-400 rounded-lg px-4 py-2 text-sm font-medium hover:bg-zinc-50 transition"
          >
            New Chat
          </button>
        </div>
      </div>

      <div className="mb-14 grid grid-cols-2 gap-10">
        <div className="rounded-2xl border border-zinc-300 bg-white p-8 shadow-sm">
          <h2 className="mb-6 text-2xl font-semibold">1. Upload Materials</h2>

          <div className="mb-6 rounded-xl border-2 border-dashed border-zinc-300 p-6">
            <div className="font-semibold">Textbooks</div>
            <div className="text-sm text-zinc-500">(PDF)</div>
          </div>

          <div className="mb-6 rounded-xl border-2 border-dashed border-zinc-300 p-6">
            <div className="font-semibold">Syllabi</div>
            <div className="text-sm text-zinc-500">(DOCX/PDF)</div>
          </div>

          <div className="mb-8 rounded-xl border-2 border-dashed border-zinc-300 p-6">
            <div className="font-semibold">Additional Material</div>
            <div className="text-sm text-zinc-500">(DOCX/PDF/PPTX)</div>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept={ACCEPTED_FILE_INPUT}
            onChange={onFilesSelected}
            className="hidden"
          />

          <button
            onClick={openFilePicker}
            className="w-full rounded-lg border border-zinc-400 py-3 text-sm font-medium transition hover:bg-zinc-50"
          >
            Browse Files
          </button>

          {files.length > 0 ? (
            <div className="mt-6 rounded-xl border border-zinc-200 p-4">
              <div className="mb-3 text-sm font-semibold">Selected Files</div>
              <ul className="space-y-2 text-sm">
                {files.map((f) => {
                  const key = `${f.name}-${f.size}`;
                  return (
                    <li
                      key={key}
                      className="flex items-center justify-between rounded-lg border border-zinc-200 px-3 py-2"
                    >
                      <div>
                        <div className="truncate font-medium">{f.name}</div>
                        <div className="text-xs text-zinc-500">{formatSize(f.size)}</div>
                      </div>
                      <button
                        onClick={() => removeFile(key)}
                        className="rounded-md border border-zinc-300 px-2 py-1 text-xs hover:bg-zinc-50"
                      >
                        Remove
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : (
            <div className="mt-6 text-sm text-zinc-500">No files selected yet.</div>
          )}
        </div>

        <div className="flex flex-col rounded-2xl border border-zinc-300 bg-white p-8 shadow-sm">
          <h2 className="mb-6 text-2xl font-semibold">2. Define Topics & Generate</h2>

          <div className="flex flex-1 flex-col">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Enter subjects, specific topics, or learning goals..."
              className="h-48 w-full resize-none rounded-lg border border-zinc-300 bg-white p-4 text-sm leading-6 placeholder:text-zinc-400 focus:outline-none focus:ring-2 focus:ring-slate-700"
            />

            <button
              onClick={handleGenerate}
              className="mt-6 w-full rounded-lg bg-slate-800 py-3 text-sm font-semibold text-white transition hover:bg-slate-900"
            >
              Generate Study Plan
            </button>
          </div>
        </div>
      </div>

      <div className="overflow-hidden rounded-2xl border border-zinc-300 bg-white shadow-sm">
        <div className="flex items-center justify-between bg-slate-800 px-8 py-5 text-white">
          <h2 className="text-xl font-semibold">3. Your Personalized Study Plan Output</h2>
          <button
            onClick={handleDownload}
            disabled={!hasPlan}
            className={`rounded-lg border border-white px-4 py-2 transition ${
              hasPlan
                ? "hover:bg-white hover:text-slate-800"
                : "cursor-not-allowed opacity-50"
            }`}
          >
            Download Plan
          </button>
        </div>

        <div className="space-y-6 p-8 text-sm leading-relaxed">
          <div className="rounded-xl border border-zinc-300 bg-white p-6">
            {plan ? (
              sources.length > 0 ? (
                renderPlanWithClickableCitations(plan)
              ) : (
                <div className="prose prose-slate max-w-none">
                  <ReactMarkdown>{plan}</ReactMarkdown>
                </div>
              )
            ) : (
              <span className="italic text-zinc-500">Generated plan will appear here.</span>
            )}
          </div>

          {sources.length > 0 && (
            <div className="rounded-xl border border-zinc-300 bg-zinc-50 p-6">
              <h3 className="mb-3 font-semibold">Citations</h3>

              <div className="mb-5 flex flex-wrap gap-2">
                {sources.map((src) => {
                  const href = buildSourceHref(src.file_url);

                  return (
                    <div key={src.id} className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => scrollToSource(src.id)}
                        className="inline-flex items-center gap-2 rounded-full border border-zinc-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-zinc-100"
                      >
                        <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-slate-800 text-xs font-semibold text-white">
                          {src.id}
                        </span>
                        <span>{src.source}</span>
                      </button>

                      {href && (
                        <a
                          href={href}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-sm text-slate-700 underline hover:text-slate-900"
                        >
                          Open
                        </a>
                      )}
                    </div>
                  );
                })}
              </div>

              <h3 className="mb-3 font-semibold">References</h3>

              <div className="space-y-3">
                {sources.map((src) => {
                  const isActive = activeSourceId === src.id;
                  const href = buildSourceHref(src.file_url);

                  return (
                    <div
                      key={src.id}
                      id={`source-${src.id}`}
                      className={`rounded-lg border p-4 transition ${
                        isActive
                          ? "border-slate-700 bg-white shadow-sm"
                          : "border-zinc-200 bg-white"
                      }`}
                    >
                      <div className="mb-2 flex items-center gap-2">
                        <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-slate-800 text-xs font-semibold text-white">
                          {src.id}
                        </span>

                        {href ? (
                          <a
                            href={href}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="font-medium underline hover:text-slate-900"
                          >
                            {src.file_name || src.source}
                          </a>
                        ) : (
                          <span className="font-medium">{src.file_name || src.source}</span>
                        )}
                      </div>

                      <p className="text-sm text-zinc-600">{src.preview}</p>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="flex gap-4">
            <input
              value={modText}
              onChange={(e) => setModText(e.target.value)}
              placeholder={
                hasPlan
                  ? "Ask to modify your study plan..."
                  : "Generate a plan first..."
              }
              disabled={!hasPlan}
              className="flex-1 rounded-lg border border-zinc-300 px-4 py-3 focus:outline-none focus:ring-2 focus:ring-slate-700"
              onKeyDown={(e) => {
                if (e.key === "Enter") handleSendModification();
              }}
            />
            <button
              onClick={handleSendModification}
              disabled={!hasPlan}
              className="rounded-lg bg-slate-800 px-6 text-white transition hover:bg-slate-900 disabled:opacity-50"
            >
              Send
            </button>
          </div>

          <p className="text-xs text-zinc-500">
            Tip: Adjust topics, change the schedule, or focus on specific areas.
          </p>
        </div>
      </div>
    </div>
  );
}
