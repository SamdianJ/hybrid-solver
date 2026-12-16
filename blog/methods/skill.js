// The article contains both measured outcomes. Switch the RMS flag and the
// output directory together so readers can run both examples side by side.
(() => {
  const demo = document.querySelector(".skill-demo");
  const choices = demo.querySelector(".skill-choices");
  const panels = demo.querySelectorAll(".skill-case");
  const command = demo.querySelector("pre code");
  const copy = demo.querySelector("button");
  const label = copy.textContent;
  const original = command.textContent;
  let timer;

  function showCase() {
    const id = choices.querySelector("input:checked").value;
    for (const panel of panels) panel.hidden = panel.id !== id;
    command.textContent = id === "carry" ? original :
      original.replace("--max-carry-rms-mm", "--max-position-rms-mm").replace("decision-carry", "decision-full");
    copy.textContent = label;
  }

  choices.addEventListener("change", showCase);
  showCase();
  choices.hidden = false;
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(command.textContent);
      copy.textContent = copy.dataset.done;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(command);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copy.textContent = copy.dataset.manual;
    }
    clearTimeout(timer);
    timer = setTimeout(() => { copy.textContent = label; }, 2000);
  });
})();
