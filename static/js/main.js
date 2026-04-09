/* Deep Fake Audio and Video Detection — Main JS */

// Animate confidence bars on page load
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.conf-fill').forEach(el => {
    const target = el.style.width;
    el.style.width = '0';
    setTimeout(() => el.style.width = target, 200);
  });
});
