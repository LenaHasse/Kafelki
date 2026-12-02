import { useEffect, useRef, useState } from "react";
import { Upload, FileJson, Siren, Video, Pause, Play, Square } from "lucide-react";
import "./App.css";

const STATE_POLL_MS = 250;
const ACTIVE_STATUSES = new Set(["loading", "running", "paused"]);

const STATUS_TEXT = {
    uploading: "Uploading video…",
    loading: "Loading detectors…",
    running: "Live analysis",
    paused: "Paused",
    finished: "Analysis complete",
    stopped: "Analysis stopped",
    error: "Analysis failed",
};

async function readJson(response) {
    const data = await response.json().catch(() => null);
    if (!response.ok) {
        throw new Error(data?.error ?? "The analysis backend is unavailable. Try again when it is running.");
    }
    return data;
}

function App() {
    const fileInput = useRef(null);
    const [videoName, setVideoName] = useState("");
    const [videoError, setVideoError] = useState("");
    const [session, setSession] = useState(null);
    const [state, setState] = useState(null);
    const [uploading, setUploading] = useState(false);
    const [requestError, setRequestError] = useState("");
    const [backend, setBackend] = useState(null);

    const status = uploading ? "uploading" : state?.status;
    const active = ACTIVE_STATUSES.has(status) || uploading;
    const hasFrame = (state?.frames_analyzed ?? 0) > 0;

    // Show which devices the models run on, and pick up an analysis started with `--app film.mp4`.
    useEffect(() => {
        let cancelled = false;
        fetch("/api/health").then(readJson).then(data => !cancelled && setBackend(data)).catch(() => {});
        fetch("/api/live/current").then(readJson).then(data => {
            if (cancelled || !data.session) return;
            setSession(current => current ?? data.session);
            setVideoName(current => current || data.session.name);
        }).catch(() => {});
        return () => {
            cancelled = true;
        };
    }, []);

    // Poll the statistics of the newest analysed frame while the video plays.
    useEffect(() => {
        if (!session) return;
        let cancelled = false;
        let timer;

        async function poll() {
            try {
                const data = await readJson(await fetch(`/api/live/${session.id}/state`));
                if (cancelled) return;
                setState(data);
                if (!ACTIVE_STATUSES.has(data.status)) return;
            } catch (error) {
                if (cancelled) return;
                setRequestError(error.message);
            }
            timer = setTimeout(poll, STATE_POLL_MS);
        }

        poll();
        return () => {
            cancelled = true;
            clearTimeout(timer);
        };
    }, [session]);

    // Stop the backend when the page closes, so it does not keep analysing for nobody.
    useEffect(() => {
        if (!session) return;
        const stop = () => navigator.sendBeacon(`/api/live/${session.id}/stop`);
        window.addEventListener("pagehide", stop);
        return () => window.removeEventListener("pagehide", stop);
    }, [session]);

    async function selectVideo(event) {
        const [file] = event.currentTarget.files;
        event.currentTarget.value = "";
        if (!file) return;

        if (!/\.mp4$/i.test(file.name)) {
            setVideoError("Choose a video file with the .mp4 extension.");
            return;
        }
        if (file.size === 0) {
            setVideoError("The selected MP4 is empty. Choose another file.");
            return;
        }

        setVideoError("");
        setRequestError("");
        setVideoName(file.name);
        setSession(null);
        setState(null);
        setUploading(true);

        try {
            const data = await readJson(await fetch("/api/live", {
                method: "POST",
                headers: { "Content-Type": "video/mp4", "X-Filename": encodeURIComponent(file.name) },
                body: file,
            }));
            setSession(data);
        } catch (error) {
            setRequestError(error.message);
        } finally {
            setUploading(false);
        }
    }

    async function control(action) {
        try {
            setState(await readJson(await fetch(`/api/live/${session.id}/${action}`, { method: "POST" })));
        } catch (error) {
            setRequestError(error.message);
        }
    }

    async function exportJson() {
        try {
            const data = await readJson(await fetch(`/api/live/${session.id}/records`));
            const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
            const url = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = url;
            link.download = `${videoName.replace(/\.mp4$/i, "")}_vehicles.json`;
            link.click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        } catch (error) {
            setRequestError(error.message);
        }
    }

    const error = requestError || state?.error;
    let details = null;
    if (hasFrame) {
        details = `${state.vehicles} vehicles in the current frame · ${state.timestamp_s.toFixed(1)} s`
            + ` · latency ${Math.round(state.processing_latency_ms)} ms`;
    } else if (status === "loading") {
        details = "The first start loads the models and takes a few seconds.";
    }

    return (
        <div className="app">
            <header>
                <img src="/logo.png" alt="Kafelki" />
                <span>Intel Edge AI Challenge</span>
            </header>

            <main>
                <h1>Emergency Vehicle Detection</h1>
                <p>Emergency vehicles and flashing lights recognition</p>

                <div className="statistics">
                    <div className="tile mint">
                        <span>Pipeline FPS</span>
                        <h2>{hasFrame ? state.pipeline_fps.toFixed(1) : "—"}</h2>
                    </div>

                    <div className="tile yellow">
                        <span>Active vehicles</span>
                        <h2>{hasFrame ? state.active_vehicles : "—"}</h2>
                    </div>

                    <div className={`tile blue${state?.emergency_active ? " alert" : ""}`}>
                        <span>Flashing lights</span>
                        <h2>{hasFrame ? (state.emergency_active ? "Yes" : "No") : "—"}</h2>
                    </div>

                    <div className="tile orange" title="From the first visible flash to emergency_active: true">
                        <span>Alert latency</span>
                        <h2>{state?.alert_latency_s != null ? `${state.alert_latency_s.toFixed(2)} s` : "—"}</h2>
                        {state?.alerts > 1 && <small>avg {state.alert_latency_avg_s.toFixed(2)} s · {state.alerts} alerts</small>}
                    </div>
                </div>

                <div className="video-container">
                    {session ? (
                        <img key={session.id} src={session.stream_url} alt={`Live analysis of ${videoName}`} />
                    ) : (
                        <div className="placeholder">
                            <Video size={48} />
                            <p>{uploading ? "Uploading video…" : "Upload a video to begin"}</p>
                        </div>
                    )}
                </div>
                {videoName && <p className="video-filename">{videoName}</p>}
                {videoError && <p className="video-error" role="alert">{videoError}</p>}

                <div className="status">
                    <Siren size={30} aria-hidden="true" />
                    <div>
                        <h3 role="status">{STATUS_TEXT[status] ?? "Waiting for analysis"}</h3>
                        {details && <p>{details}</p>}
                        {error && <p className="video-error" role="alert">{error}</p>}
                    </div>
                </div>

                <div className="actions">
                    <button type="button" className="upload-button" disabled={uploading}
                        onClick={() => fileInput.current.click()}>
                        <Upload size={20} aria-hidden="true" />
                        {videoName ? "Replace MP4" : "Upload MP4"}
                    </button>
                    <input
                        ref={fileInput}
                        type="file"
                        accept=".mp4,video/mp4"
                        onChange={selectVideo}
                        hidden
                    />

                    <button type="button" className="control-button"
                        disabled={!session || !["running", "paused"].includes(status)}
                        onClick={() => control(status === "paused" ? "resume" : "pause")}>
                        {status === "paused" ? <Play size={20} aria-hidden="true" /> : <Pause size={20} aria-hidden="true" />}
                        {status === "paused" ? "Resume" : "Pause"}
                    </button>

                    <button type="button" className="control-button" disabled={!session || !active}
                        onClick={() => control("stop")}>
                        <Square size={20} aria-hidden="true" />
                        Stop
                    </button>

                    <button type="button" className="export-button" disabled={!hasFrame} onClick={exportJson}>
                        <FileJson size={20} aria-hidden="true" />
                        Export JSON
                    </button>
                </div>
            </main>

            <footer>
                Kafelki · Emergency Vehicle Detection
                {backend?.devices && ` · vehicles: ${backend.devices.vehicles}`
                    + (backend.devices.beacons ? ` · beacons: ${backend.devices.beacons}` : "")}
            </footer>
        </div>
    );
}

export default App;
