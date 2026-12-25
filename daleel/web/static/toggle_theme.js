() => {
    const isDarkNow = !document.body.classList.contains('dark');
    document.body.classList.toggle('dark', isDarkNow);
    document.documentElement.classList.toggle('dark', isDarkNow);
    const gApp = document.querySelector('gradio-app');
    if (gApp) gApp.classList.toggle('dark', isDarkNow);
    try { localStorage.setItem('fq-theme-mode', isDarkNow ? 'dark' : 'light'); } catch(e) {}
    const btn = document.getElementById('fq-theme-btn');
    if (btn) {
        const b = btn.tagName === 'BUTTON' ? btn : (btn.querySelector('button') || btn);
        b.innerText = isDarkNow ? "Light" : "Dark";
    }
}
