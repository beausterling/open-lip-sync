(() => {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.documentElement.classList.add('js');

  // Copy buttons
  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const text = document.getElementById(btn.dataset.copy).innerText;
      try { await navigator.clipboard.writeText(text); } catch {
        const ta = document.createElement('textarea');
        ta.value = text; document.body.appendChild(ta); ta.select();
        document.execCommand('copy'); ta.remove();
      }
      btn.textContent = 'Copied'; btn.classList.add('done');
      setTimeout(() => { btn.textContent = 'Copy'; btn.classList.remove('done'); }, 1600);
    });
  });

  // Hero sound toggle
  const hero = document.getElementById('heroVideo');
  const sound = document.querySelector('[data-sound]');
  if (hero && sound) {
    if (reduce) { hero.removeAttribute('autoplay'); hero.pause(); }
    sound.addEventListener('click', () => {
      const on = hero.muted;
      hero.muted = !on;
      if (on) { hero.currentTime = 0; hero.play(); }
      sound.setAttribute('aria-pressed', String(on));
      sound.textContent = on ? 'Mute' : 'Play with sound';
    });
  }

  // Gallery clips play on hover / tap, or when scrolled into view on touch screens
  const touch = window.matchMedia('(hover: none)').matches;
  document.querySelectorAll('[data-hoverplay]').forEach((v) => {
    const fig = v.closest('figure');
    fig.addEventListener('mouseenter', () => v.play().catch(() => {}));
    fig.addEventListener('mouseleave', () => v.pause());
    fig.addEventListener('click', () => (v.paused ? v.play() : v.pause()));
  });
  if (touch && !reduce && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => (e.isIntersecting ? e.target.play().catch(() => {}) : e.target.pause()));
    }, { threshold: 0.6 });
    document.querySelectorAll('[data-hoverplay]').forEach((v) => io.observe(v));
  }

  // Reveal on scroll
  const items = document.querySelectorAll('.reveal');
  if (reduce || !('IntersectionObserver' in window)) {
    items.forEach((el) => el.classList.add('in'));
  } else {
    const ro = new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); ro.unobserve(e.target); } });
    }, { threshold: 0.15, rootMargin: '0px 0px -40px 0px' });
    items.forEach((el) => ro.observe(el));
  }

  // The logo mouth says "hello" when you hover the wordmark
  const mouth = document.querySelector('[data-talk]');
  if (mouth && !reduce) {
    const word = ['eh', 'l', 'oh', 'mbp', 'eh'];
    ['eh', 'l', 'oh', 'mbp'].forEach((n) => { const i = new Image(); i.src = `/media/m-${n}.png`; });
    let busy = false;
    mouth.closest('a').addEventListener('mouseenter', () => {
      if (busy) return; busy = true;
      word.forEach((n, i) => setTimeout(() => {
        mouth.src = `/media/m-${n}.png`;
        if (i === word.length - 1) busy = false;
      }, i * 110));
    });
  }
})();
