import { useMemo, useRef, useState } from "react";
import ReactMarkdown from 'react-markdown';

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
    ];

    if (nonPlanPrefixes.some((prefix) => trimmed.startsWith(prefix))) {
      return false;
    }

    return !trimmed.includes("[Update unavailable:");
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
      return ACCEPTED_EXTENSIONS.some((extension) => loweredName.endsWith(extension));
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
      combined.forEach((file) =>
        map.set(`${file.name}-${file.size}`, file)
      );
      return Array.from(map.values());
    });

    e.target.value = "";
  };

  const removeFile = (key) => {
    setFiles((prev) =>
      prev.filter((f) => `${f.name}-${f.size}` !== key)
    );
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

    if (stage === "upload") {
      return "We couldn't upload your files. Please check them and try again.";
    }

    if (stage === "modify") {
      return "We couldn't update your study plan right now. Please try your request again.";
    }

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
    if (files.length === 0) {
      return { ok: true, uploaded: false };
    }

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));
    formData.append("session_id", sessionId);
    formData.append("course_hint", courseHint);

    const uploadRes = await fetch("http://localhost:5000/upload", {
      method: "POST",
      body: formData,
    });

    if (!uploadRes.ok) {
      const detail = await readErrorPayload(uploadRes);
      return {
        ok: false,
        message: getFriendlyErrorMessage({
          stage: "upload",
          status: uploadRes.status,
          detail,
        }),
      };
    }

    setFiles([]);
    return { ok: true, uploaded: true };
  };

  /* GENERATE PLAN */

  const handleGenerate = async () => {
    const trimmed = input.trim();
    if (!trimmed) return;

    setPlan("Searching documents and generating plan...");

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

      const response = await fetch("http://localhost:5000/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: trimmed, session_id: sessionId }),
      });

      const data = await response.json();
      if (!response.ok) {
        setPlan(
          getFriendlyErrorMessage({
            stage: "generate",
            status: response.status,
            detail: data.detail || data.error || "",
          })
        );
        return;
      }
      setPlan(data.plan || "We couldn't generate a study plan from that request. Please try again.");
    } catch (err) {
      setPlan("We couldn't connect to the StudyPlanner server. Please make sure the backend is running and try again.");
    }
  };

  const handleResetConversation = async () => {
    try {
      await fetch("http://localhost:5000/reset_session", {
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
  setPlan(prev => prev + "\n\n(Modifying...)");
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

    const response = await fetch("http://localhost:5000/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ 
        // Rely on backend session memory for continuity; only send the modification request.
        prompt: req,
        session_id: sessionId,
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      setPlan(
        originalPlan +
          "\n\n[Update unavailable: " +
          getFriendlyErrorMessage({
            stage: "modify",
            status: response.status,
            detail: data.detail || data.error || "",
          }) +
          "]"
      );
      return;
    }
    setPlan(
      data.plan ||
        originalPlan +
          "\n\n[Update unavailable: We couldn't update the study plan right now. Please try again.]"
    );
  } catch (err) {
    setPlan(
      originalPlan +
        "\n\n[Update unavailable: We couldn't reach the StudyPlanner server. Please try again.]"
    );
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

  /* UI */

  return (
    <div className="min-h-screen bg-zinc-100 px-10 py-8">
      {/* Header */}
      <div className="flex items-center gap-4 mb-10">
        <div className="w-14 h-14 border-2 border-zinc-800 rounded-lg flex items-center justify-center text-xl">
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

      {/* Top Two Cards */}
      <div className="grid grid-cols-2 gap-10 mb-14">
        {/* Upload Materials */}
        <div className="bg-white border border-zinc-300 rounded-2xl shadow-sm p-8">
          <h2 className="text-2xl font-semibold mb-6">
            1. Upload Materials
          </h2>

          <div className="border-2 border-dashed border-zinc-300 rounded-xl p-6 mb-6">
            <div className="font-semibold">Textbooks</div>
            <div className="text-zinc-500 text-sm">(PDF)</div>
          </div>

          <div className="border-2 border-dashed border-zinc-300 rounded-xl p-6 mb-6">
            <div className="font-semibold">Syllabi</div>
            <div className="text-zinc-500 text-sm">(DOCX/PDF)</div>
          </div>

          <div className="border-2 border-dashed border-zinc-300 rounded-xl p-6 mb-8">
            <div className="font-semibold">Additional Material</div>
            <div className="text-zinc-500 text-sm">(DOCX/PDF/PPTX)</div>
          </div>

          {/* Hidden File Input */}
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
            className="w-full border border-zinc-400 rounded-lg py-3 text-sm font-medium hover:bg-zinc-50 transition"
          >
            Browse Files
          </button>

          {/* File List */}
          {files.length > 0 ? (
            <div className="mt-6 border border-zinc-200 rounded-xl p-4">
              <div className="text-sm font-semibold mb-3">
                Selected Files
              </div>
              <ul className="space-y-2 text-sm">
                {files.map((f) => {
                  const key = `${f.name}-${f.size}`;
                  return (
                    <li
                      key={key}
                      className="flex items-center justify-between border border-zinc-200 rounded-lg px-3 py-2"
                    >
                      <div>
                        <div className="font-medium truncate">
                          {f.name}
                        </div>
                        <div className="text-xs text-zinc-500">
                          {formatSize(f.size)}
                        </div>
                      </div>
                      <button
                        onClick={() => removeFile(key)}
                        className="text-xs border border-zinc-300 rounded-md px-2 py-1 hover:bg-zinc-50"
                      >
                        Remove
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : (
            <div className="mt-6 text-sm text-zinc-500">
              No files selected yet.
            </div>
          )}
        </div>

        {/* Define Topics */}
        <div className="bg-white border border-zinc-300 rounded-2xl shadow-sm p-8 flex flex-col">
          <h2 className="text-2xl font-semibold mb-6">
            2. Define Topics & Generate
          </h2>

          <div className="flex-1 flex flex-col">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Enter subjects, specific topics, or learning goals..."
              className="w-full h-48 border border-zinc-300 rounded-lg p-4 text-sm leading-6
                         placeholder:text-zinc-400 bg-white resize-none
                         focus:outline-none focus:ring-2 focus:ring-slate-700"
            />

            <button
              onClick={handleGenerate}
              className="mt-6 w-full bg-slate-800 text-white rounded-lg py-3 text-sm font-semibold
                         hover:bg-slate-900 transition"
            >
              Generate Study Plan
            </button>
          </div>
        </div>
      </div>

      {/* OUTPUT SECTION */}
      <div className="bg-white border border-zinc-300 rounded-2xl shadow-sm overflow-hidden">
  <div className="bg-slate-800 text-white px-8 py-5 flex justify-between items-center">
    <h2 className="text-xl font-semibold">
      3. Your Personalized Study Plan Output
    </h2>
    <button
      onClick={handleDownload}
      disabled={!hasPlan}
      className={`border border-white rounded-lg px-4 py-2 transition ${
        hasPlan
          ? "hover:bg-white hover:text-slate-800"
          : "opacity-50 cursor-not-allowed"
      }`}
    >
      Download Plan
    </button>
  </div>

  <div className="p-8 space-y-6 text-sm leading-relaxed">
    <div className="border border-zinc-300 rounded-xl p-6 bg-white prose prose-slate max-w-none">
      {plan ? (
        <ReactMarkdown>{plan}</ReactMarkdown>
      ) : (
        <span className="text-zinc-500 italic">Generated plan will appear here.</span>
      )}
    </div>
         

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
              className="flex-1 border border-zinc-300 rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-slate-700"
              onKeyDown={(e) => {
                if (e.key === "Enter")
                  handleSendModification();
              }}
            />
            <button
              onClick={handleSendModification}
              disabled={!hasPlan}
              className="bg-slate-800 text-white px-6 rounded-lg hover:bg-slate-900 transition disabled:opacity-50"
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
