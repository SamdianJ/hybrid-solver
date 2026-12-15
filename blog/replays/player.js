// One paired movie at a time. Both images and the clock are encoded in the same frame.
(() => {
  const root = document.getElementById("compare");
  const runs = window.hybridRuns;
  if (!root || !runs) return;
  const base = new URL(".", document.currentScript.src);
  const tasks = {
    bowls: ["双手叠碗", "Wuji Hand", "搬运碗心", "五碗中最大碗心差"],
    l1: ["原位旋拧", "Sharpa · L1", "螺母轴向", "螺母轴向位置差"],
    l2: ["取料装配", "Sharpa · L2", "螺母中心", "螺母中心位置差"],
  };
  const contacts = { hydro: "水弹性", sdf: "SDF", convex: "凸分解" };
  const views = { wall: "速度对比", sync: "动作对齐" };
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
      <div role="group" aria-label="操作任务" class="hs-tasks">${buttons("task", tasks)}</div>
      <div role="group" aria-label="接触模型" class="hs-contacts">${buttons("contact", contacts)}</div>
    </div>
    <div class="hs-grid">
      <div role="group" aria-label="对比方式" class="hs-switch">${buttons("view", views)}</div>
      <div class="hs-deck">
        <button type="button" class="hs-screen" aria-label="播放对比视频">
          <video playsinline muted preload="none"></video>
          <span>${play}</span>
        </button>
        <div class="hs-controls">
          <button type="button" class="hs-play" aria-label="播放">${play}</button>
          <input class="hs-seek" aria-label="视频进度（秒），左右键逐帧查看" type="range" min="0" value="0">
          <output aria-live="off"></output>
          <select aria-label="播放速度">
            <option value="0.25">0.25×</option><option value="0.5">0.5×</option>
            <option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option>
          </select>
          <button type="button" class="hs-full" aria-label="切换全屏" title="全屏">${expand}</button>
        </div>
      </div>
      <div class="hs-stats">
        <div class="hs-values" aria-live="polite"></div>
        <div class="hs-plot"></div>
        <button class="hs-jump" type="button"></button>
      </div>
    </div>
    <div class="hs-caption"><span></span><a download>下载 MP4 ↓</a></div>
    <div class="hs-error" role="status"></div>`;
  const find = selector => root.querySelector(selector);
  const video = find("video"), screen = find(".hs-screen"), deck = find(".hs-deck");
  const seek = find(".hs-seek"), speed = find("select"), jump = find(".hs-jump");
  const plot = find(".hs-plot"), error = find(".hs-error");
  const fps = 25;
  let duration, mark, cursor, animation, readout;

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
    const title = sync ? names[3] + " · mm" : "仿真进度 · s";
    plot.innerHTML = `<div>${title}<span>${peak.toFixed(sync ? 3 : 1)}</span></div>
      <svg viewBox="0 0 300 100" preserveAspectRatio="none" role="img" aria-label="${title}">
        <path class="hs-rules" d="M0 9H300 M0 52H300 M0 95H300"/>
        ${series}
        <path class="hs-guide" d="M${x(mark)} 9V95"/>
        <circle cx="${x(mark)}" cy="9" r="4"/>
        <path class="hs-cursor" d="M0 0V100"/>
      </svg>
      <div><span>0</span><span>${sync ? "仿真时间" : "实测耗时"} · ${duration.toFixed(2)} s</span></div>`;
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
    video.setAttribute("aria-label", [tasks[task][0], contacts[contact], views[view], "左侧优化前，右侧优化后"].join("，"));
    find(".hs-caption a").href = video.src;
    find(".hs-caption span").textContent = sync ?
      "同一仿真时刻，两侧使用相同机位。曲线保留每 50 ms 内的最大位置差，峰值按 200 Hz 原始记录计算。" :
      "按逐周期实测耗时回放。右侧先完成后保持终态，渲染耗时未计入测速。";
    const lines = (run, label, color) => `<div class="hs-line">
      <span class="${color}">${label}</span><span>${run.wall.toFixed(2)} s</span><b>${run.rtf.toFixed(3)}× RTF</b></div>`;
    find(".hs-values").innerHTML = sync ? `
      <div class="hs-total"><strong>${item.rms.toFixed(3)}<small> mm</small></strong><span>${tasks[task][2]}<br>RMS 差</span></div>
      <div class="hs-line"><span>全程峰值</span><b>${item.peak.toFixed(3)} mm</b></div>
      <div class="hs-line"><span>峰值时刻</span><b>${item.at.toFixed(3)} s</b></div>` : `
      <div class="hs-total"><strong>${(a.wall/b.wall).toFixed(2)}<small>×</small></strong><span>全程提速<br>节省 ${(a.wall-b.wall).toFixed(2)} s</span></div>
      ${lines(a,"优化前","hs-before")}${lines(b,"优化后","hs-after")}`;
    graph(item, sync);
    jump.textContent = sync ? "定位峰值附近的画面 →" : "跳到优化完成时刻 →";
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
    readout = frame => {
      if (!item.frameError || (!frame && video.paused && !deck.classList.contains("inspected"))) {
        label.textContent = "点击曲线可定位画面";
        left.textContent = right.textContent = "";
        return;
      }
      const time = run => (run.frameMs[Math.min(frame, run.frameMs.length-1)]/1000).toFixed(3)+" s";
      label.textContent = sync ? "当前帧位置差" : "仿真时间";
      left.textContent = sync ? "" : time(a);
      right.textContent = sync ? item.frameError[Math.min(frame, item.frameError.length-1)].toFixed(3)+" mm" : time(b);
    };
    update();
    if (playing) start();
    if (Object.keys(changes).length && location.protocol !== "file:") {
      url.searchParams.delete("t");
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
    const t = Math.min(duration, video.currentTime);
    const frame = Math.floor(video.currentTime*fps + 1e-6);
    seek.value = frame/fps;
    seek.style.setProperty("--played", 100*t/duration + "%");
    find("output").textContent = `${Math.min(frame/fps, duration).toFixed(2)} / ${duration.toFixed(2)} s`;
    readout(frame);
    cursor.setAttribute("transform", `translate(${300*t/duration},0)`);
    if (!video.paused) animation = requestAnimationFrame(update);
  }

  function start() {
    video.playbackRate = Number(speed.value);
    video.play().catch(e => {
      if (e.name !== "AbortError") error.textContent = "播放失败，请尝试下载 MP4 或在支持 H.264 的浏览器中打开。";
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
  video.onerror = () => {error.textContent = "视频暂时无法加载，请检查连接或下载 MP4。";};
  video.onplay = video.onpause = video.onended = () => {
    deck.classList.toggle("inspected", video.currentTime > 0 && !video.ended);
    deck.classList.toggle("playing", !video.paused);
    find(".hs-play").innerHTML = video.paused ? play : pause;
    const label = video.paused ? "播放" : "暂停";
    find(".hs-play").setAttribute("aria-label", label);
    screen.setAttribute("aria-label", label+"对比视频");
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
        <td>${item.rms.toFixed(3)}</td><td><button data-case="${id}">播放 ↗</button></td></tr>`);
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
  select();
  const startTime = Number(url.searchParams.get("t"));
  if (startTime > 0 && startTime <= duration) go(startTime);
})();
