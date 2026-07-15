// Minimal API client shared across pages. Token kept in localStorage.
const AVAP = (() => {
  const TOKEN_KEY = 'avap_token';
  const token = () => localStorage.getItem(TOKEN_KEY);

  async function request(path, opts = {}) {
    const headers = opts.headers || {};
    if (token()) headers['Authorization'] = 'Bearer ' + token();
    const res = await fetch(path, { ...opts, headers });
    if (res.status === 401) { logout(); throw new Error('Session expired'); }
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    return res.status === 204 ? null : res.json();
  }

  async function login(email, password) {
    const body = new URLSearchParams({ username: email, password });
    const res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body,
    });
    if (!res.ok) {
      let detail = 'Login failed';
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    const data = await res.json();
    localStorage.setItem(TOKEN_KEY, data.access_token);
    return data;
  }

  function logout() {
    localStorage.removeItem(TOKEN_KEY);
    if (!location.pathname.startsWith('/login')) location.href = '/login';
  }

  return {
    login, logout, token,
    get: (p) => request(p),
    post: (p, b) => request(p, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(b),
    }),
  };
})();

// Wire up topbar chrome on every page.
(async () => {
  const logoutLink = document.getElementById('logout-link');
  if (logoutLink) logoutLink.addEventListener('click', (e) => { e.preventDefault(); AVAP.logout(); });

  if (!AVAP.token()) { if (!location.pathname.startsWith('/login')) AVAP.logout(); return; }
  try {
    const me = await AVAP.get('/api/auth/me');
    const chip = document.getElementById('user-chip');
    if (chip) { chip.textContent = me.email + ' · ' + me.role; chip.classList.remove('hidden'); }
    if (logoutLink) logoutLink.classList.remove('hidden');
  } catch (_) { /* handled by request() */ }
})();
