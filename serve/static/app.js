/* EdgeWILD dashboard application (Vue 3, no build step) */
const { createApp } = Vue;

createApp({
  data() {
    return {
      classes: ["empty", "human_walk", "human_run", "animal"],
      pretty: {
        empty: "Empty (no motion)",
        human_walk: "Human - walking",
        human_run: "Human - running",
        animal: "Animal (quadruped)",
      },
      probs: { empty: 0.25, human_walk: 0.25, human_run: 0.25, animal: 0.25 },
      pred: "empty", conf: 0, ready: false, scenario: "empty",
      events: [], lastMs: 0, preprocMs: 0, totalMs: 0, msHist: [],
      metaSizeKb: "152", windowS: "2.05", online: false, heat: null,
    };
  },

  computed: {
    verdictTheme() { return this.ready ? "c-" + this.pred : ""; },
    bannerTheme() {
      if (!this.ready) return "clear";
      if (this.pred === "animal") return "alert";
      if (this.pred === "human_run") return "warn";
      if (this.pred === "human_walk") return "info";
      return "clear";
    },
    avgMs() {
      if (!this.msHist.length) return "--";
      return (this.msHist.reduce((a, b) => a + b, 0) / this.msHist.length).toFixed(2);
    },
    budgetPct() {
      if (!this.totalMs) return "--";
      return (this.totalMs / 50 * 100).toFixed(1);
    },
  },

  methods: {
    async poll() {
      try {
        const r = await fetch("/api/predict");
        const d = await r.json();
        this.online = true;
        if (!d.ready) { this.ready = false; return; }
        this.ready = true;
        this.probs = d.probs; this.pred = d.pred; this.conf = d.conf;
        this.lastMs = d.latency_ms;
        this.preprocMs = d.preproc_ms;
        this.totalMs = d.total_ms;
        this.msHist.push(d.latency_ms);
        if (this.msHist.length > 100) this.msHist.shift();
        this.heat = d.heat;
        this.$nextTick(() => this.drawHeat());
      } catch (e) {
        this.online = false;
      }
    },

    async refreshEvents() {
      try {
        const r = await fetch("/api/events");
        const d = await r.json();
        this.events = d.events || [];
      } catch (e) { /* offline */ }
    },

    async loadMeta() {
      try {
        const r = await fetch("/api/meta");
        const d = await r.json();
        this.metaSizeKb = d.model ? Math.round(d.model.size_kb) : "152";
        this.windowS = (d.window_s || 2.048).toFixed(1);
        this.scenario = (await (await fetch("/api/scenario")).json()).class;
      } catch (e) { /* offline */ }
    },

    async setScenario(cls) {
      try {
        await fetch("/api/scenario", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ class: cls }),
        });
        this.scenario = cls;
        this.ready = false;
      } catch (e) { /* offline */ }
    },

    /* Size the spectrogram canvas to the space actually available inside
       its panel (explicit px for width, height AND bitmap). This removes
       any dependency on replaced-element flex/grid sizing quirks, so the
       canvas can never overflow its card, in any browser or zoom level. */
    fitCanvas() {
      const cv = document.getElementById("spectro");
      if (!cv) return;
      const row = cv.parentElement;
      if (!row) return;
      const axis = row.querySelector(".axis-y");
      const dpr = window.devicePixelRatio || 1;
      const avail = Math.max(160,
        row.clientWidth - (axis ? axis.offsetWidth : 0) - 8);
      /* Lower the height cap on short laptop windows so the whole
         dashboard stays in view (paired with the compact media query). */
      const capH = window.innerHeight < 730 ? 230 : 300;
      const dispH = Math.min(capH, Math.max(120, Math.round(avail * 300 / 640)));
      cv.style.width = avail + "px";
      cv.style.height = dispH + "px";
      const bw = Math.max(2, Math.round(avail * dpr));
      const bh = Math.max(2, Math.round(dispH * dpr));
      if (cv.width !== bw) cv.width = bw;
      if (cv.height !== bh) cv.height = bh;
    },

    drawHeat() {
      const cv = document.getElementById("spectro");
      if (!cv || !this.heat) return;
      this.fitCanvas();
      const ctx = cv.getContext("2d");
      const rows = this.heat.length;              // 30 subcarriers
      const cols = this.heat[0].length;           // 128 time bins
      const off = document.createElement("canvas");
      off.width = cols; off.height = rows;
      const octx = off.getContext("2d");
      const img = octx.createImageData(cols, rows);
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          const v = Math.max(-3, Math.min(3, this.heat[i][j]));
          const t = (v + 3) / 6;                  // 0..1
          const p = (i * cols + j) * 4;
          // Crystal-blue ramp: deep navy -> accent blue -> white
          const c0 = [10, 22, 40], c1 = [45, 122, 179], c2 = [232, 240, 248];
          let a, b;
          if (t < 0.5) { a = c0; b = c1; } else { a = c1; b = c2; }
          const u = t < 0.5 ? t / 0.5 : (t - 0.5) / 0.5;
          img.data[p] = a[0] + (b[0] - a[0]) * u;
          img.data[p + 1] = a[1] + (b[1] - a[1]) * u;
          img.data[p + 2] = a[2] + (b[2] - a[2]) * u;
          img.data[p + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, cv.width, cv.height);
    },

    fmtTime(t) {
      const d = new Date(t * 1000);
      return d.toLocaleTimeString([], { hour12: false });
    },
  },

  mounted() {
    this.loadMeta();
    this.timer = setInterval(() => this.poll(), 700);
    this.etimer = setInterval(() => this.refreshEvents(), 1500);
    this.onResize = () => { if (this.ready) this.drawHeat(); };
    window.addEventListener("resize", this.onResize);
    this.poll();
    this.refreshEvents();
  },

  beforeUnmount() {
    clearInterval(this.timer); clearInterval(this.etimer);
    window.removeEventListener("resize", this.onResize);
  },
}).mount("#app");
