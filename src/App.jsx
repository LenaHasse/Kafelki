import { useState } from "react";
import { Upload, FileJson, Siren, Video } from "lucide-react";
import "./App.css";

function App() {
    const [video, setVideo] = useState(null);

    function uploadVideo(event) {
        const file = event.target.files[0];

        if (file) {
            setVideo(URL.createObjectURL(file));
        }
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
                        <h2>—</h2>
                    </div>

                    <div className="tile yellow">
                        <span>Active vehicles</span>
                        <h2>—</h2>
                    </div>

                    <div className="tile blue">
                        <span>Flashing lights</span>
                        <h2>—</h2>
                    </div>

                    <div className="tile orange">
                        <span>Confidence</span>
                        <h2>—</h2>
                    </div>
                </div>

                <div className="video-container">
                    {video ? (
                        <video src={video} controls />
                    ) : (
                        <div className="placeholder">
                            <Video size={48} />
                            <p>Upload a video to begin</p>
                        </div>
                    )}
                </div>

                <div className="status">
                    <Siren size={30} />
                    <div>
                        <h3>Waiting for analysis</h3>
                        <p>No detection data available</p>
                    </div>
                </div>

                <div className="actions">
                    <label className="upload-button">
                        <Upload size={20} />
                        Upload MP4
                        <input
                            type="file"
                            accept="video/mp4"
                            onChange={uploadVideo}
                            hidden
                        />
                    </label>

                    <button className="export-button" disabled>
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