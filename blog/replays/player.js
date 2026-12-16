// One paired movie at a time. Both images and the clock are encoded in the same frame.
(() => {
  const root = document.getElementById("compare");
  const runs = window.hybridRuns;
  if (!root || !runs) return;
  const base = new URL(".", document.currentScript.src);
  const english = document.documentElement.lang === "en";
  const t = (zh, en) => english ? en : zh;
  const tasks = english ? {
    bowls: ["Bowl stacking", "Wuji Hand", "Bowl carry", "Max bowl offset"],
    l1: ["Threading", "Sharpa · L1", "Nut axis", "Axial offset"],
    l2: ["Pick & thread", "Sharpa · L2", "Nut center", "Nut center offset"],
  } : {
    bowls: ["双手叠碗", "Wuji Hand", "搬运碗心", "五碗中最大碗心差"],
    l1: ["原位旋拧", "Sharpa · L1", "螺母轴向", "螺母轴向位置差"],
    l2: ["取料装配", "Sharpa · L2", "螺母中心", "螺母中心位置差"],
  };
  const contacts = { hydro: t("水弹性", "Hydroelastic"), sdf: "SDF", convex: t("凸分解", "Convex") };
  const views = { wall: t("速度对比", "Speed"), sync: t("动作对齐", "Motion") };
  const url = new URL(location.href);
  const choice = (key, options, fallback) => {
    const value = url.searchParams.get(key);
    return Object.hasOwn(options, value) ? value : fallback;
  };
  const active = { task: choice("task", tasks, "bowls"), contact: choice("contact", contacts, "hydro"),
                   view: choice("view", views, "wall") };
  const icon = path => `<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="${path}"/></svg>`;
  const play = icon("M6 3.5 21 12 6 20.5Z");
  const pause = icon("M5 4H10V20H5ZM14 4H19V20H14Z");
  const expand = icon("M3 3H10V5H5V10H3ZM14 3H21V10H19V5H14ZM19 14H21V21H14V19H19ZM3 14H5V19H10V21H3Z");
  const buttons = (name, labels) => Object.entries(labels).map(([key, label]) =>
    `<button type="button" data-set="${name}" value="${key}">${name === "task" ?
      `<img alt="" src="${base}${key}.webp"><span>${label[0]}<small>${label[1]}</small></span>` : label}</button>`).join("");
  root.innerHTML = `
    <div class="hs-tabs">
      <div role="group" aria-label="${t("操作任务", "Task")}" class="hs-tasks">${buttons("task", tasks)}</div>
      <div role="group" aria-label="${t("接触模型", "Contact model")}" class="hs-contacts">${buttons("contact", contacts)}</div>
    </div>
    <div class="hs-grid">
      <div role="group" aria-label="${t("对比方式", "Comparison mode")}" class="hs-switch">${buttons("view", views)}</div>
      <div class="hs-deck">
        <button type="button" class="hs-screen" aria-label="${t("播放对比视频", "Play comparison")}">
          <span class="hs-film">
            <video playsinline muted preload="none"></video>
            <span class="hs-labels" aria-hidden="true"></span>
          </span>
          <span class="hs-start">${play}</span>
        </button>
        <div class="hs-controls">
          <button type="button" class="hs-play" aria-label="${t("播放", "Play")}">${play}</button>
          <input class="hs-seek" aria-label="${t("视频进度（秒），左右键逐帧查看", "Time in seconds. Use the arrow keys to step through frames.")}" type="range" min="0" value="0">
          <output aria-live="off"></output>
          <select aria-label="${t("播放速度", "Playback speed")}">
            <option value="0.25">0.25×</option><option value="0.5">0.5×</option>
            <option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option>
          </select>
          <button type="button" class="hs-full" aria-label="${t("切换全屏", "Toggle fullscreen")}" title="${t("全屏", "Fullscreen")}">${expand}</button>
        </div>
      </div>
      <div class="hs-stats">
        <div class="hs-values" aria-live="polite"></div>
        <div class="hs-plot"></div>
        <button class="hs-jump" type="button"></button>
      </div>
    </div>
    <div class="hs-caption"><span></span><a download>${t("下载 MP4 ↓", "MP4 with Chinese labels ↓")}</a></div>
    <div class="hs-error" role="status"></div>`;
  const find = selector => root.querySelector(selector);
  const video = find("video"), screen = find(".hs-screen"), deck = find(".hs-deck");
  const seek = find(".hs-seek"), speed = find("select"), jump = find(".hs-jump");
  const plot = find(".hs-plot"), error = find(".hs-error");
  const fps = 25;
  let duration, mark, cursor, animation, readout;

  // English labels use the same recorded ticks as the original 25 fps movies and posters.
  function filmLabels(labels, item, view) {
    const holder = find(".hs-labels");
    const sync = view === "sync";
    const [a, b] = item.runs;
    holder.innerHTML = `
      <span class="hs-strip hs-head">${item.runs.map((run, i) =>
        `<span><b>${i ? "Optimized" : "Baseline"}</b><small>${run.rtf.toFixed(3)}× RTF</small><em></em></span>`
      ).join("")}</span>
      <span class="hs-strip hs-phase"><span><b></b><em></em></span><span><b></b><em></em></span></span>
      <span class="hs-summary"><span>${tasks[active.task][0]} · ${contacts[active.contact]}</span><b></b><em></em></span>`;
    const clocks = holder.querySelectorAll(".hs-head em");
    const phases = holder.querySelectorAll(".hs-phase b");
    const metrics = holder.querySelectorAll(".hs-phase em");
    const stamp = holder.querySelector(".hs-summary b"), total = holder.querySelector(".hs-summary em");
    let last;
    return frame => {
      if (last === frame) return;
      last = frame;
      const now = Math.min(frame/fps, duration);
      item.runs.forEach((run, i) => {
        const ids = labels[view][i], k = Math.min(frame, ids.length-1);
        const [phase, metric] = window.hybridLabels.text[ids[k]];
        const time = sync ? now : run.frameMs[k]/1000;
        clocks[i].textContent = (k === ids.length-1 ? "Done " : "Sim ") + time.toFixed(3) + " s";
        phases[i].textContent = phase;
        metrics[i].textContent = metric;
      });
      stamp.textContent = sync ? "Matched time" : "Elapsed " + now.toFixed(2) + " s";
      total.textContent = sync ? "Offset " + item.frameError[Math.min(frame, item.frameError.length-1)].toFixed(3) + " mm" :
        "Speedup " + (a.wall/b.wall).toFixed(2) + "×";
    };
  }

  function graph(item, sync) {
    const [a, b] = item.runs;
    const peak = sync ? item.peak : item.sim;
    const x = t => 300*t/duration;
    const y = v => 95 - 86*v/peak;
    const line = (values, cls) => {
      const points = values.map(([t, v]) => `${x(t).toFixed(2)},${y(v).toFixed(2)}`).join(" ");
      return `<polyline class="${cls}" points="${points}"/>`;
    };
    const track = (run, cls) => line([...run.times.map((ms,i) => [ms/1000, i*.05]), [duration, item.sim]], cls);
    const series = sync ? line(item.error.map((v,i) => [i*.05,v]), "hs-delta") :
      track(a,"hs-before") + track(b,"hs-after");
    const names = tasks[active.task];
    const title = sync ? names[3] + " · mm" : t("仿真进度 · s", "Simulation time · s");
    plot.innerHTML = `<div>${title}<span>${peak.toFixed(sync ? 3 : 1)}</span></div>
      <svg viewBox="0 0 300 100" preserveAspectRatio="none" role="img" aria-label="${title}">
        <path class="hs-rules" d="M0 9H300 M0 52H300 M0 95H300"/>
        ${series}
        <path class="hs-guide" d="M${x(mark)} 9V95"/>
        <circle cx="${x(mark)}" cy="9" r="4"/>
        <path class="hs-cursor" d="M0 0V100"/>
      </svg>
      <div><span>0</span><span>${sync ? t("仿真时间", "Simulated") : t("实测耗时", "Elapsed")} · ${duration.toFixed(2)} s</span></div>`;
    cursor = find(".hs-cursor");
  }

  function select(changes = {}) {
    const playing = !video.paused;
    video.pause();
    Object.assign(active, changes);
    const {task, contact, view} = active;
    const item = runs[task + "-" + contact], [a,b] = item.runs, sync = view === "sync";
    const movie = `${base}${task}-${contact}-${view}`;
    duration = sync ? item.sim : a.wall;
    mark = sync ? item.at : b.wall;
    for (const button of root.querySelectorAll("[data-set]")) {
      button.setAttribute("aria-pressed", active[button.dataset.set] === button.value);
    }
    deck.classList.remove("inspected");
    video.preload = "none";
    video.poster = movie + ".webp";
    video.src = movie + ".mp4";
    video.load();
    error.textContent = "";
    const sides = t("左侧优化前，右侧优化后", "Baseline on the left, optimized on the right");
    video.setAttribute("aria-label", [tasks[task][0], contacts[contact], views[view], sides].join(t("，", ", ")));
    find(".hs-caption a").href = video.src;
    find(".hs-caption span").textContent = sync ?
      t("同一仿真时刻，两侧使用相同机位。曲线保留每 50 ms 内的最大位置差，峰值按 200 Hz 原始记录计算。",
        "Both runs share the same simulation time and camera. The plot shows the largest offset in each 50 ms window. We locate the peak at 200 Hz.") :
      t("按逐周期实测耗时回放。右侧先完成后保持终态，渲染耗时未计入测速。",
        "Each side follows its measured cycle times. The optimized run holds its final pose when it finishes. Timing excludes rendering.");
    const saved = (a.wall-b.wall).toFixed(2) + " s";
    const lines = (run, label, color) => `<div class="hs-line">
      <span class="${color}">${label}</span><span>${run.wall.toFixed(2)} s</span><b>${run.rtf.toFixed(3)}× RTF</b></div>`;
    find(".hs-values").innerHTML = sync ? `
      <div class="hs-total"><strong>${item.rms.toFixed(3)}<small> mm</small></strong><span>${tasks[task][2]}<br>${t("RMS 差", "RMS offset")}</span></div>
      <div class="hs-line"><span>${t("全程峰值", "Peak offset")}</span><b>${item.peak.toFixed(3)} mm</b></div>
      <div class="hs-line"><span>${t("峰值时刻", "Time of peak")}</span><b>${item.at.toFixed(3)} s</b></div>` : `
      <div class="hs-total"><strong>${(a.wall/b.wall).toFixed(2)}<small>×</small></strong><span>${t("全程提速", "Speedup")}<br>${t("节省 " + saved, saved + " saved")}</span></div>
      ${lines(a,t("优化前","Baseline"),"hs-before")}${lines(b,t("优化后","Optimized"),"hs-after")}`;
    graph(item, sync);
    jump.textContent = sync ? t("定位峰值附近的画面 →", "Jump near peak offset →") :
      t("跳到优化完成时刻 →", "Jump to optimized finish →");
    seek.step = 1/fps;
    seek.max = Math.ceil(duration*fps)/fps;
    speed.value = "1";
    find(".hs-values").insertAdjacentHTML("beforeend",
      '<div class="hs-current" aria-live="off"><span></span><b></b><b></b></div>');
    const [label, left, right] = find(".hs-current").children;
    if (!sync) {
      left.className = "hs-before";
      right.className = "hs-after";
    }
    const labels = english && window.hybridLabels?.[task + "-" + contact];
    const overlay = labels && filmLabels(labels, item, view);
    readout = frame => {
      const poster = !frame && video.paused && !deck.classList.contains("inspected");
      if (overlay) overlay(poster ? labels.poster[view] : frame);
      if (!item.frameError || poster) {
        label.textContent = t("点击曲线可定位画面", "Click the plot to seek");
        left.textContent = right.textContent = "";
        return;
      }
      const time = run => (run.frameMs[Math.min(frame, run.frameMs.length-1)]/1000).toFixed(3)+" s";
      label.textContent = sync ? t("当前帧位置差", "Frame offset") : t("仿真时间", "Sim time");
      left.textContent = sync ? "" : time(a);
      right.textContent = sync ? item.frameError[Math.min(frame, item.frameError.length-1)].toFixed(3)+" mm" : time(b);
    };
    update();
    if (playing) start();
    if (Object.keys(changes).length && location.protocol !== "file:") {
      url.searchParams.delete("t");
      url.searchParams.delete("rate");
      for (const [key, value] of Object.entries(active)) url.searchParams.set(key, value);
      url.hash = location.hash;
      history.replaceState(null, "", url);
    }
    document.querySelectorAll("[data-case]").forEach(btn => {
      btn.closest("tr").classList.toggle("current", btn.dataset.case === task+"-"+contact);
    });
  }

  function update() {
    cancelAnimationFrame(animation);
    const seconds = Math.min(duration, video.currentTime);
    const frame = Math.floor(video.currentTime*fps + 1e-6);
    seek.value = frame/fps;
    seek.style.setProperty("--played", 100*seconds/duration + "%");
    find("output").textContent = `${Math.min(frame/fps, duration).toFixed(2)} / ${duration.toFixed(2)} s`;
    readout(frame);
    cursor.setAttribute("transform", `translate(${300*seconds/duration},0)`);
    if (!video.paused) animation = requestAnimationFrame(update);
  }

  function start() {
    video.playbackRate = Number(speed.value);
    video.play().catch(e => {
      if (e.name !== "AbortError") error.textContent = t("播放失败，请尝试下载 MP4 或在支持 H.264 的浏览器中打开。",
        "Playback failed. Download the MP4 or try a browser that supports H.264.");
    });
  }
  function toggle() {
    if (video.paused) start();
    else video.pause();
  }
  function go(t) {
    video.pause();
    video.preload = "auto";
    deck.classList.add("inspected");
    // Seek just inside the requested frame, including the final partial interval.
    const frame = t >= duration ? Math.ceil(duration*fps) : Math.floor(t*fps + 1e-6);
    video.currentTime = frame/fps + .005;
    update();
  }
  screen.onclick = find(".hs-play").onclick = toggle;
  jump.onclick = () => go((active.view === "wall" ? Math.ceil(mark*fps) : Math.round(mark*fps))/fps);
  find(".hs-plot").onclick = e => {
    const box = find(".hs-plot svg").getBoundingClientRect();
    go(duration*Math.max(0,Math.min(1,(e.clientX-box.left)/box.width)));
  };
  seek.oninput = () => go(Number(seek.value));
  speed.onchange = () => {video.playbackRate = Number(speed.value);};
  video.onloadedmetadata = () => {video.playbackRate = Number(speed.value);};
  video.onseeking = video.onseeked = update;
  video.onerror = () => {
    error.textContent = t("视频暂时无法加载，请检查连接或下载 MP4。", "Video unavailable. Check your connection or download the MP4.");
  };
  video.onplay = video.onpause = video.onended = () => {
    deck.classList.toggle("inspected", video.currentTime > 0 && !video.ended);
    deck.classList.toggle("playing", !video.paused);
    find(".hs-play").innerHTML = video.paused ? play : pause;
    const label = video.paused ? t("播放", "Play") : t("暂停", "Pause");
    find(".hs-play").setAttribute("aria-label", label);
    screen.setAttribute("aria-label", label + t("对比视频", " comparison"));
    update();
  };
  find(".hs-full").onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (deck.requestFullscreen) deck.requestFullscreen();
    else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
    else window.open(video.src, "_blank", "noopener");
  };
  for (const button of root.querySelectorAll("[data-set]")) {
    button.onclick = () => {
      if (button.value !== active[button.dataset.set]) select({[button.dataset.set]:button.value});
    };
  }
  const table = document.querySelector("#results tbody");
  if (table) {
    for (const [id, item] of Object.entries(runs)) {
      const [task,contact] = id.split("-"), [a,b] = item.runs;
      table.insertAdjacentHTML("beforeend", `<tr>
        <th scope="row">${tasks[task][0]}</th><td>${contacts[contact]}</td>
        <td>${a.wall.toFixed(2)}</td><td>${b.wall.toFixed(2)}</td>
        <td>${a.rtf.toFixed(3)} → ${b.rtf.toFixed(3)}</td><td><b>${(a.wall/b.wall).toFixed(2)}×</b></td>
        <td>${item.rms.toFixed(3)}</td><td><button data-case="${id}">${t("播放 ↗", "Play ↗")}</button></td></tr>`);
    }
    table.onclick = e => {
      const button = e.target.closest("[data-case]");
      if (!button) return;
      const [task,contact] = button.dataset.case.split("-");
      select({task,contact});
      root.scrollIntoView({block:"start"});
      start();
    };
  }
  // Carry the selection, inspected frame and article section across language editions.
  const language = document.querySelector("a.language");
  if (language) {
    const target = new URL(language.href);
    const transfer = () => {
      target.hash = location.hash;
      target.search = "";
      if (video.currentTime || speed.value !== "1" || active.task !== "bowls" ||
          active.contact !== "hydro" || active.view !== "wall") {
        target.search = new URLSearchParams(active);
        if (video.currentTime) target.searchParams.set("t", Math.min(duration, Math.floor(video.currentTime*fps)/fps));
        if (speed.value !== "1") target.searchParams.set("rate", speed.value);
      }
      language.href = target;
    };
    language.onclick = language.onauxclick = language.oncontextmenu = transfer;
  }
  select();
  const rate = url.searchParams.get("rate");
  if ([...speed.options].some(option => option.value === rate)) speed.value = rate;
  const startTime = Number(url.searchParams.get("t") || NaN);
  if (startTime >= 0 && startTime <= duration) go(startTime);
})();
