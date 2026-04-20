import * as alphaTab from "https://cdn.jsdelivr.net/npm/@coderline/alphatab@1.8.1/dist/alphaTab.min.mjs";

const ALPHATAB_SOUND_FONT =
  "https://cdn.jsdelivr.net/npm/@coderline/alphatab@1.8.1/dist/soundfont/sonivox.sf2";

const examplesRoot = document.getElementById("examples");
const template = document.getElementById("example-template");

loadExamples();

async function loadExamples() {
  try {
    const response = await fetch("tab_examples/examples.json");

    if (!response.ok) {
      throw new Error(`Could not load examples.json: ${response.status}`);
    }

    const examples = await response.json();
    examples.forEach(renderExample);
  } catch (error) {
    console.error("Could not load examples", error);
    examplesRoot.textContent = "Examples could not be loaded.";
  }
}

function renderExample(example) {
  const fragment = template.content.cloneNode(true);
  const card = fragment.querySelector(".example-card");
  const title = fragment.querySelector(".example-title");
  const audio = fragment.querySelector(".audio-player");
  const audioLink = fragment.querySelector(".audio-link");
  const tabLink = fragment.querySelector(".tab-link");
  const renderTarget = fragment.querySelector(".tab-render");
  const viewport = fragment.querySelector(".tab-viewport");
  const status = fragment.querySelector(".tab-status");
  const stopButton = fragment.querySelector(".tab-stop");
  const playButton = fragment.querySelector(".tab-play");
  const playIconPath = playButton.querySelector("path");
  const time = fragment.querySelector(".tab-time");

  title.textContent = example.title;
  audio.src = example.audio;
  audioLink.href = example.audio;
  audioLink.download = "";
  tabLink.href = example.gp5;
  tabLink.download = "";

  examplesRoot.appendChild(fragment);

  try {
    const api = new alphaTab.AlphaTabApi(renderTarget, {
      file: example.gp5,
      display: {
        layoutMode: alphaTab.LayoutMode.Page,
        scale: 0.9,
      },
      player: {
        enablePlayer: true,
        soundFont: ALPHATAB_SOUND_FONT,
        scrollElement: viewport,
      },
    });

    stopButton.addEventListener("click", () => api.stop());
    playButton.addEventListener("click", () => api.playPause());

    api.renderStarted.on(() => {
      status.textContent = "Rendering tablature...";
    });

    api.renderFinished.on(() => {
      status.textContent = "Tablature ready";
    });

    api.playerReady.on(() => {
      stopButton.disabled = false;
      playButton.disabled = false;
      status.textContent = "Tablature and tab playback ready";
    });

    api.playerStateChanged.on((event) => {
      const isPlaying = event.state === alphaTab.synth.PlayerState.Playing;
      playButton.setAttribute("aria-label", isPlaying ? "Pause tab playback" : "Play tab playback");
      playIconPath.setAttribute("d", isPlaying ? "M7 5h4v14H7zM13 5h4v14h-4z" : "M8 5v14l11-7z");
    });

    api.playerPositionChanged.on((event) => {
      time.textContent = `${formatTime(event.currentTime)} / ${formatTime(event.endTime)}`;
    });

    api.error.on((error) => {
      showTabError(status, card, error);
    });
  } catch (error) {
    showTabError(status, card, error);
  }
}

function formatTime(milliseconds) {
  const totalSeconds = Math.max(0, Math.floor(milliseconds / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function showTabError(status, card, error) {
  console.error("alphaTab failed to initialize or render", error);
  status.classList.add("is-error");
  card.classList.add("has-tab-error");
  status.textContent = "Tablature viewer could not load. The audio and GP5 download are still available.";
}
