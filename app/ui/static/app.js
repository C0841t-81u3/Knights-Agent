// Keyboard shortcut: Cmd/Ctrl+Enter to submit on home page
document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    const btn = document.getElementById('run-btn');
    if (btn && !btn.disabled) btn.click();
  }
});
