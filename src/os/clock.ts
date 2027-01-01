const FORMAT = new Intl.DateTimeFormat('en-US', { weekday: 'short', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false });

export function startClock(el: HTMLElement): void {
  const tick = () => {
    el.textContent = FORMAT.format(new Date());
  };
  tick();
  setInterval(tick, 15_000);
}
