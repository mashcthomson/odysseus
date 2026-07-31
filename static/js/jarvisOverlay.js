// static/js/jarvisOverlay.js
// Prototype: a TTS-reactive ambient visualization, plus a Document
// Picture-in-Picture "floating Jarvis" pop-out. Additive module — does not
// modify chat.js/app.js. Listens for tts:start / tts:level / tts:end /
// tts:error, dispatched from tts-ai.js.
//
// createVisualizer(canvas) can attach to ANY canvas (main-window or a fresh
// one created inside the PiP document). The canvas is created fresh per
// surface rather than moved between documents — not because moving a plain
// 2D canvas is unsafe (round-3 consult confirmed it isn't, in current
// Chrome/Edge), but because the main window and the PiP window are
// intentionally separate surfaces/modes (e.g. a future navigable graph in
// the main window alongside an ambient PiP view), and a fresh canvas avoids
// PiP-close teardown/restyle bookkeeping for no real benefit here.
//
// Only one ambient render loop should run at a time — see pause()/resume()
// below and how openJarvisOverlay() uses them.

function createVisualizer(canvas) {
    // The canvas may live in the PiP document, not the opener's — always
    // drive timing/sizing/events off the window that actually owns it.
    // Using the bare `window` global here would tie the PiP view's
    // animation and resize handling to the opener's window instead.
    const ownerWindow = canvas.ownerDocument.defaultView || window;
    const ctx = canvas.getContext('2d');
    let level = 0;       // smoothed amplitude, 0..1
    let speaking = false;
    let raf = null;
    let t = 0;
    let paused = false;

    function resize() {
        const dpr = Math.min(ownerWindow.devicePixelRatio || 1, 2);
        const rect = canvas.parentElement
            ? canvas.parentElement.getBoundingClientRect()
            : { width: canvas.width, height: canvas.height };
        canvas.width = Math.max(1, Math.floor(rect.width * dpr));
        canvas.height = Math.max(1, Math.floor(rect.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function draw() {
        t += 1;
        // CSS-pixel space: setTransform in resize() already scales drawing
        // commands by the device pixel ratio, so math here must use the
        // logical (CSS) size, not the scaled backing-store canvas.width/height.
        const w = canvas.clientWidth || canvas.width;
        const h = canvas.clientHeight || canvas.height;
        const cx = w / 2, cy = h / 2;
        ctx.clearRect(0, 0, w, h);

        // idle: slow ambient breathing. speaking: level-driven pulse.
        const idlePulse = 0.5 + 0.5 * Math.sin(t / 40);
        const amount = speaking ? level : idlePulse * 0.25;
        const baseR = Math.min(w, h) * 0.18;
        const rings = 3;

        for (let i = 0; i < rings; i++) {
            const spread = i / rings;
            const r = baseR * (1 + spread * 1.6) + amount * baseR * 1.8 * (1 - spread * 0.4);
            const alpha = (speaking ? 0.55 : 0.25) * (1 - spread * 0.7);
            ctx.beginPath();
            ctx.arc(cx, cy, Math.max(0, r), 0, Math.PI * 2);
            ctx.strokeStyle = `rgba(90, 200, 255, ${alpha.toFixed(3)})`;
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(cx, cy, baseR * (0.6 + amount * 0.5), 0, Math.PI * 2);
        ctx.fillStyle = `rgba(90, 200, 255, ${(speaking ? 0.35 : 0.15).toFixed(2)})`;
        ctx.fill();

        if (!paused) raf = ownerWindow.requestAnimationFrame(draw);
    }

    function onStart() { speaking = true; }
    function onLevel(e) {
        const target = Math.min(1, (e.detail && e.detail.rms) || 0);
        level += (target - level) * 0.35; // smoothing
    }
    function onEnd() { speaking = false; level = 0; }

    // tts:* events are always dispatched from tts-ai.js in the opener's
    // window, regardless of which document this canvas lives in — so these
    // three listen on the real global `window`, not ownerWindow.
    window.addEventListener('tts:start', onStart);
    window.addEventListener('tts:level', onLevel);
    window.addEventListener('tts:end', onEnd);
    window.addEventListener('tts:error', onEnd);

    // Resize/animation timing belong to whichever window actually renders
    // this canvas (main window or the PiP window).
    ownerWindow.addEventListener('resize', resize);
    const resizeObserver = new ownerWindow.ResizeObserver(resize);
    if (canvas.parentElement) resizeObserver.observe(canvas.parentElement);
    resize();
    draw();

    return {
        pause() {
            paused = true;
            if (raf) { ownerWindow.cancelAnimationFrame(raf); raf = null; }
        },
        resume() {
            if (!paused) return;
            paused = false;
            draw();
        },
        destroy() {
            if (raf) ownerWindow.cancelAnimationFrame(raf);
            window.removeEventListener('tts:start', onStart);
            window.removeEventListener('tts:level', onLevel);
            window.removeEventListener('tts:end', onEnd);
            window.removeEventListener('tts:error', onEnd);
            ownerWindow.removeEventListener('resize', resize);
            resizeObserver.disconnect();
        },
    };
}

let _pipWindow = null;
let _pipVisualizer = null;
let _mainVisualizer = null; // set by mountAmbientWidget; paused while PiP is open
let _opening = false; // guards against a second click starting a concurrent requestWindow()

async function openJarvisOverlay() {
    if (!('documentPictureInPicture' in window)) {
        console.warn('[jarvisOverlay] Document Picture-in-Picture not supported in this browser.');
        return { ok: false, reason: 'unsupported' };
    }
    if (_pipWindow) {
        _pipWindow.focus();
        return { ok: true, reason: 'already-open' };
    }
    if (_opening) {
        return { ok: false, reason: 'already-opening' };
    }
    _opening = true;

    let pipWindow;
    try {
        // width/height are hints only — the browser may clamp or remember
        // the user's last size/position across reopens.
        pipWindow = await window.documentPictureInPicture.requestWindow({
            width: 260,
            height: 260,
        });
    } catch (err) {
        console.warn('[jarvisOverlay] requestWindow() rejected:', err);
        _opening = false;
        return { ok: false, reason: 'rejected', error: String(err) };
    }
    _pipWindow = pipWindow;

    try {
        // Styles don't inherit into the PiP document — inject minimal inline CSS.
        const style = pipWindow.document.createElement('style');
        style.textContent = `
            html, body { margin: 0; height: 100%; background: #0b0f14; overflow: hidden; }
            canvas { display: block; width: 100%; height: 100%; }
        `;
        pipWindow.document.head.appendChild(style);

        const canvas = pipWindow.document.createElement('canvas');
        pipWindow.document.body.appendChild(canvas);
        _pipVisualizer = createVisualizer(canvas);
    } catch (err) {
        // Partial setup failed — close the PiP window rather than leaving a
        // blank/broken one open, and fall back to the docked widget.
        console.warn('[jarvisOverlay] PiP content setup failed, closing:', err);
        pipWindow.close();
        _pipWindow = null;
        _opening = false;
        return { ok: false, reason: 'setup-failed', error: String(err) };
    }

    // Only one ambient render loop should run at a time.
    if (_mainVisualizer) _mainVisualizer.pause();

    pipWindow.addEventListener('pagehide', () => {
        if (_pipVisualizer) _pipVisualizer.destroy();
        _pipVisualizer = null;
        _pipWindow = null;
        if (_mainVisualizer) _mainVisualizer.resume();
    });

    _opening = false;
    return { ok: true };
}

function closeJarvisOverlay() {
    if (_pipWindow) _pipWindow.close();
}

// Self-mount a small ambient widget in the main window — non-intrusive,
// bottom-right corner. Doubles as the pop-out trigger. This is a prototype
// mount point only; the real redesign will replace this with the actual
// central-surface layout once the concept is validated.
function mountAmbientWidget() {
    const wrap = document.createElement('div');
    wrap.id = 'jarvis-ambient-widget';
    wrap.title = 'Click to pop out (Jarvis overlay prototype)';
    Object.assign(wrap.style, {
        position: 'fixed',
        right: '18px',
        bottom: '18px',
        width: '96px',
        height: '96px',
        borderRadius: '50%',
        background: 'rgba(11, 15, 20, 0.85)',
        border: '1px solid rgba(90, 200, 255, 0.35)',
        cursor: 'pointer',
        zIndex: 999999,
        overflow: 'hidden',
    });
    const canvas = document.createElement('canvas');
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    wrap.appendChild(canvas);
    document.body.appendChild(wrap);

    _mainVisualizer = createVisualizer(canvas);

    wrap.addEventListener('click', () => {
        openJarvisOverlay().then((res) => {
            if (res.ok) return;
            if (res.reason === 'unsupported') {
                alert('This browser does not support Document Picture-in-Picture (Chrome/Edge 116+ required).');
            } else if (res.reason === 'rejected') {
                console.warn('[jarvisOverlay] pop-out failed, staying docked:', res.error);
            }
        });
    });
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mountAmbientWidget);
} else {
    mountAmbientWidget();
}

// Manual test hook: run `window.__ttsTestPulse()` in devtools to simulate a
// TTS turn without needing real audio — useful for verifying the visualizer
// reacts before wiring up a live voice.
window.__ttsTestPulse = function (durationMs = 3000) {
    window.dispatchEvent(new CustomEvent('tts:start', { detail: {} }));
    const start = performance.now();
    const id = setInterval(() => {
        const elapsed = performance.now() - start;
        const rms = 0.3 + 0.5 * Math.abs(Math.sin(elapsed / 200));
        window.dispatchEvent(new CustomEvent('tts:level', { detail: { rms } }));
        if (elapsed > durationMs) {
            clearInterval(id);
            window.dispatchEvent(new CustomEvent('tts:end', { detail: {} }));
        }
    }, 50);
};

export { createVisualizer, openJarvisOverlay, closeJarvisOverlay };
