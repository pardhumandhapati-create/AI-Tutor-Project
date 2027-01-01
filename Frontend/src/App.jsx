import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  GraduationCap,
  MessageSquare,
  Image,
  Mic,
  Video,
  Send,
  Code2,
  Menu,
  Plus,
  BookOpen,
  Sparkles,
  Settings,
  User
} from "lucide-react";
import axios from "axios";
import "./App.css";

const tutorModes = [
  {
    id: "text",
    title: "Text Tutor",
    description: "Ask questions and learn concepts",
    icon: MessageSquare
  },
  {
    id: "image",
    title: "Image Tutor",
    description: "Understand images and diagrams",
    icon: Image
  },
  {
    id: "audio",
    title: "Audio Tutor",
    description: "Learn through audio",
    icon: Mic
  },
  {
    id: "video",
    title: "Video Tutor",
    description: "Learn from video content",
    icon: Video
  },
  {
    id: "dsa",
    title: "DSA Tutor",
    description: "Learn Data Structures and Algorithms",
    icon: Code2
 }
];

function App() {
  const [activeMode, setActiveMode] = useState("text");
  const [question, setQuestion] = useState("");
  const [response, setResponse] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [sources, setSources] = useState([]);
  const activeTutor = tutorModes.find(
    (mode) => mode.id === activeMode
  );
 /* const handleSubmit = (event) => {
    event.preventDefault();
    if (!question.trim()) return;
    alert("Backend integration will be added next!");
    setQuestion("");
  }; */
 /* const handleSubmit = async (event) => {
  event.preventDefault();
  if (!question.trim()) return;
  setLoading(true);
  setResponse("");
  setError("");

  try {
    const result = await axios.post(
      "http://127.0.0.1:8000/gpt/generate",
      {
        prompt: question
      }
    );

    setResponse(result.data.response);
    setQuestion("");

  } catch (err) {
    console.error("GPT API Error:", err);
    setError(
      err.response?.data?.detail ||
      "Unable to connect to AI Tutor. Please try again."
    );
  } finally {
    setLoading(false);
  }
}; */

const handleSubmit = async (event) => {
    event.preventDefault();

    if (!question.trim()) return;

    setLoading(true);
    setResponse("");
    setError("");
    setSources([]);

    try {

        let result;

        if (activeMode === "dsa") {

            // DSA RAG API
            result = await axios.post(
                "http://127.0.0.1:8000/dsa/ask",
                {
                    question: question,
                    top_k: 5
                }
            );

            setResponse(result.data.answer);
            setSources(result.data.sources || []);

        } else if (activeMode === "text") {

            // Existing GPT Text API
            result = await axios.post(
                "http://127.0.0.1:8000/gpt/generate",
                {
                    prompt: question
                }
            );

            setResponse(result.data.response);

        } else {

            setError(
                `${activeTutor.title} frontend integration is not implemented yet.`
            );

        }

        setQuestion("");

    } catch (err) {

        console.error("AI Tutor API Error:", err);

        setError(
            err.response?.data?.detail ||
            "Unable to connect to AI Tutor. Please try again."
        );

    } finally {

        setLoading(false);

    }
};

  return (
    <div className="app-container">
      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <GraduationCap size={27} />
          </div>
          <h2>AI Tutor</h2>
        </div>
        <button className="new-chat-button">
          <Plus size={19} />
          New Learning Session
        </button>
        <div className="sidebar-section">
          <p className="sidebar-heading">LEARNING</p>
          {tutorModes.map((mode) => {
            const Icon = mode.icon;
            return (
              <button
                key={mode.id}
                className={`sidebar-link ${
                  activeMode === mode.id ? "active" : ""
                }`}
                onClick={() => setActiveMode(mode.id)}
              >
                <Icon size={19} />
                {mode.title}
              </button>
            );
          })}
        </div>
        <div className="sidebar-bottom">
          <button className="sidebar-link">
            <BookOpen size={19} />
            My Learning
          </button>
          <button className="sidebar-link">
            <Settings size={19} />
            Settings
          </button>
          <div className="user-profile">
            <div className="user-avatar">
              <User size={20} />
            </div>
            <div>
              <strong>Student</strong>
              <small>AI Tutor Account</small>
            </div>
          </div>
        </div>
      </aside>
      {/* MAIN CONTENT */}
      <main className="main-content">
        <header className="top-header">
          <button className="mobile-menu">
            <Menu size={22} />
          </button>
          <div className="header-label">
            Your Personal Learning Assistant
          </div>
          <div className="status-label">
            <span></span>
            AI Tutor
          </div>
        </header>
        <section className="welcome-section">
          <div className="welcome-icon">
            <Sparkles size={25} />
          </div>
          <h1>Welcome to AI Tutor</h1>
          <p>
            Your intelligent learning companion.
            Ask questions, explore concepts and learn
            something new every day.
          </p>
        </section>
        {/* TUTOR MODE CARDS */}
        <section className="tutor-section">
          <h2>Choose your learning mode</h2>
          <div className="tutor-grid">
            {tutorModes.map((mode) => {
              const Icon = mode.icon;
              return (
                <button
                  key={mode.id}
                  className={`tutor-card ${
                    activeMode === mode.id ? "selected" : ""
                  }`}
                  onClick={() => setActiveMode(mode.id)}
                >
                  <div className="card-icon">
                    <Icon size={25} />
                  </div>
                  <h3>{mode.title}</h3>
                  <p>{mode.description}</p>
                </button>
              );
            })}
          </div>
        </section>
        {/* QUESTION INPUT */}
        <section className="question-section">
          <div className="question-heading">
            <h2>{activeTutor.title}</h2>
            <p>
              {activeTutor.description}
            </p>
          </div>
          <form
            className="question-box"
            onSubmit={handleSubmit}
          >
            <textarea
              placeholder={`Ask your ${activeTutor.title}...`}
              value={question}
              onChange={(event) =>
                setQuestion(event.target.value)
              }
              rows="3"
            />
            <div className="question-footer">
              <span>
                AI-powered learning experience
              </span>
              <button
                type="submit"
                disabled={!question.trim()}
              >
                <Send size={17} />
                 {loading ? "Generating..." : "Ask Tutor"}
              </button>
            </div>
          </form>
          {loading && (
              <div className="response-box">
                Generating your response...
              </div>
            )}

          {error && (
            <div className="error-box">
              {error}
            </div>
          )}

          {response && (
            <div className="response-box">
              <h3>AI Tutor Response</h3>
               <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {response}
               </ReactMarkdown>
            </div>
          )}
        </section>
        <footer className="main-footer">
          AI Tutor | Learn. Explore. Understand.
        </footer>
      </main>
    </div>
  );
}
export default App;
