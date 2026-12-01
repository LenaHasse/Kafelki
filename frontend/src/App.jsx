import { useEffect, useRef, useState } from "react";
import { Upload, FileJson, Siren, Video } from "lucide-react";
import "./App.css";

function frameAtTime(frames, time) {
    let first = 0;
    let last = frames.length - 1;

    while (first < last) {
        const middle = Math.ceil((first + last) / 2);
        if (frames[middle].timestamp_s <= time + 0.000001) first = middle;
        else last = middle - 1;
    }

    return first;
}

function App() {
    const fileInput = useRef(null);
    const player = useRef(null);
    const [video, setVideo] = useState(null);
    const [videoError, setVideoError] = useState("");
    const [unplayableSource, setUnplayableSource] = useState(null);
    const [analysis, setAnalysis] = useState(null);
    const [frameIndex, setFrameIndex] = useState(0);

    const result = analysis?.result;
    const source = result?.video_url ?? video?.url;
    const frame = result?.frames[frameIndex];
    const vehicles = frame?.vehicles ?? [];
    const activeVehicles = vehicles.filter(vehicle => vehicle.emergency_lights_active).length;

    useEffect(() => {
        if (video) {
            return () => URL.revokeObjectURL(video.url);
        }
    }, [video]);

    useEffect(() => {
        const element = player.current;
        if (!result || !element || !element.requestVideoFrameCallback) return;

        let callbackId = element.requestVideoFrameCallback(updateFrame);
        function updateFrame(_now, { mediaTime }) {
            setFrameIndex(frameAtTime(result.frames, mediaTime));
            callbackId = element.requestVideoFrameCallback(updateFrame);
        }

        return () => element.cancelVideoFrameCallback(callbackId);
    }, [result]);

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
        setUnplayableSource(null);
        setFrameIndex(0);
        setVideo({ name: file.name, url: URL.createObjectURL(file) });
        setAnalysis({ pending: true });

        try {
            const response = await fetch("/api/analyses", {
                method: "POST",
                headers: { "Content-Type": "video/mp4" },
                body: file,
            });
            const data = await response.json().catch(() => null);
            if (!response.ok || !data?.frames?.length) {
                throw new Error(data?.error ?? "The analysis backend is unavailable. Try again when it is running.");
            }
            setAnalysis({ result: data });
        } catch (error) {
            setAnalysis({ error: error.message });
        }
    }

    function syncFrame(event) {
        if (result) setFrameIndex(frameAtTime(result.frames, event.currentTarget.currentTime));
    }

    function exportJson() {
        const { pipeline_fps, frames } = result;
        const blob = new Blob([JSON.stringify({ pipeline_fps, frames }, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `${video.name.replace(/\.mp4$/i, "")}_vehicles.json`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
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
                        <h2>{result ? result.pipeline_fps.toFixed(1) : "—"}</h2>
                    </div>

                    <div className="tile yellow">
                        <span>Active vehicles</span>
                        <h2>{frame ? activeVehicles : "—"}</h2>
                    </div>

                    <div className="tile blue">
                        <span>Flashing lights</span>
                        <h2>{frame ? (frame.emergency_active ? "Yes" : "No") : "—"}</h2>
                    </div>
                </div>

                <div className="video-container">
                    {source && source !== unplayableSource ? (
                        <video
                            key={source}
                            ref={player}
                            src={source}
                            aria-label={video.name}
                            controls
                            playsInline
                            preload="metadata"
                            onError={() => setUnplayableSource(source)}
                            onTimeUpdate={event => {
                                if (!event.currentTarget.requestVideoFrameCallback) syncFrame(event);
                            }}
                            onSeeked={syncFrame}
                        />
                    ) : (
                        <div className="placeholder">
                            <Video size={48} />
                            <p>{source ? "Your browser could not play this MP4" : "Upload a video to begin"}</p>
                        </div>
                    )}
                </div>
                {video && <p className="video-filename">{video.name}</p>}
                {videoError && <p className="video-error" role="alert">{videoError}</p>}

                <div className="status">
                    <Siren size={30} aria-hidden="true" />
                    <div>
                        <h3 role="status">
                            {analysis?.pending ? "Uploading and analyzing video…" :
                                analysis?.error ? "Analysis failed" :
                                    result ? "Analysis complete" : "Waiting for analysis"}
                        </h3>
                        {analysis?.error && <p className="video-error" role="alert">{analysis.error}</p>}
                        {result && <p>{vehicles.length} vehicles detected in the current frame</p>}
                    </div>
                </div>

                <div className="actions">
                    <button type="button" className="upload-button" disabled={analysis?.pending}
                        onClick={() => fileInput.current.click()}>
                        <Upload size={20} aria-hidden="true" />
                        {video ? "Replace MP4" : "Upload MP4"}
                    </button>
                    <input
                        ref={fileInput}
                        type="file"
                        accept=".mp4,video/mp4"
                        onChange={selectVideo}
                        hidden
                    />

                    <button type="button" className="export-button" disabled={!result} onClick={exportJson}>
                        <FileJson size={20} />
                        Export JSON
                    </button>
                </div>
            </main>

            <footer>Kafelki · Emergency Vehicle Detection</footer>
        </div>
    );
}

export default App;
