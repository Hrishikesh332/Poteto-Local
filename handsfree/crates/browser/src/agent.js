// Handsfree page agent. Installed once per document via Runtime.evaluate.
// Every operation receives its arguments as JSON values built in Rust; no
// user text is ever concatenated into JavaScript source.
(() => {
  const KEY = '__handsfree_v1';
  if (globalThis[KEY]) return true;

  const MAX = 80;
  const norm = (s) => String(s == null ? '' : s).replace(/\s+/g, ' ').trim();
  const clip = (s, n = MAX) => {
    s = norm(s);
    return s.length > n ? s.slice(0, n - 1) + '…' : s;
  };

  const ROLES = new Set([
    'button', 'link', 'checkbox', 'radio', 'tab', 'menuitem', 'menuitemcheckbox',
    'menuitemradio', 'switch', 'option', 'combobox', 'textbox', 'searchbox',
    'slider', 'spinbutton', 'treeitem',
  ]);
  const FILLABLE_INPUTS = new Set([
    'text', 'search', 'email', 'url', 'tel', 'password', 'number', 'date',
    'datetime-local', 'month', 'week', 'time', 'color', 'range', '',
  ]);

  const refs = new Map(); // ref -> Element (survives shadow roots / iframes)
  let nextRef = 1;

  const explicitRole = (el) => {
    const r = el.getAttribute('role');
    return r ? r.trim().split(/\s+/)[0].toLowerCase() : '';
  };

  function isInteractive(el) {
    const tag = el.localName;
    if (tag === 'a') return el.hasAttribute('href');
    if (tag === 'button' || tag === 'select' || tag === 'textarea' || tag === 'summary') return true;
    if (tag === 'input') return el.type !== 'hidden';
    if (ROLES.has(explicitRole(el))) return true;
    if (el.isContentEditable) {
      const p = el.parentElement;
      return !(p && p.isContentEditable);
    }
    return false;
  }

  function implicitRole(el) {
    const r = explicitRole(el);
    if (r) return r;
    switch (el.localName) {
      case 'a': return 'link';
      case 'button': case 'summary': return 'button';
      case 'select': return el.multiple || el.size > 1 ? 'listbox' : 'combobox';
      case 'textarea': return 'textbox';
      case 'input':
        switch (el.type) {
          case 'checkbox': return 'checkbox';
          case 'radio': return 'radio';
          case 'button': case 'submit': case 'reset': case 'image': return 'button';
          case 'range': return 'slider';
          case 'number': return 'spinbutton';
          case 'search': return 'searchbox';
          case 'file': return 'button';
          default: return 'textbox';
        }
    }
    return el.isContentEditable ? 'textbox' : 'generic';
  }

  function kindOf(el) {
    if (el.localName === 'input') return 'input:' + (el.type || 'text');
    if (el.isContentEditable && !['input', 'textarea'].includes(el.localName)) return 'contenteditable';
    return el.localName;
  }

  // Text of a node, skipping form controls (so a wrapping <label> does not
  // pull in a <select>'s option list) and scripts.
  function plainText(node, skip) {
    let out = '';
    const walk = (n) => {
      if (n === skip) return;
      if (n.nodeType === 3) { out += n.nodeValue; return; }
      if (n.nodeType !== 1) return;
      const t = n.localName;
      if (t === 'select' || t === 'textarea' || t === 'input' || t === 'script' || t === 'style') return;
      for (const c of n.childNodes) walk(c);
      if (t === 'br' || t === 'p' || t === 'div') out += ' ';
    };
    walk(node);
    return out;
  }

  const isField = (el) =>
    el.localName === 'select' || el.localName === 'textarea' ||
    (el.localName === 'input' && !['button', 'submit', 'reset', 'image'].includes(el.type));

  function accName(el) {
    let n = '';
    const lb = el.getAttribute('aria-labelledby');
    if (lb) {
      const root = el.getRootNode();
      n = lb.split(/\s+/).map((id) => {
        const t = root.getElementById ? root.getElementById(id) : el.ownerDocument.getElementById(id);
        return t ? plainText(t) : '';
      }).join(' ');
    }
    if (!norm(n)) n = el.getAttribute('aria-label') || '';
    if (!norm(n) && el.labels && el.labels.length) n = [...el.labels].map((l) => plainText(l, el)).join(' ');
    if (!norm(n) && el.localName === 'input') {
      if (['submit', 'button', 'reset'].includes(el.type)) n = el.value || (el.type === 'submit' ? 'Submit' : el.type === 'reset' ? 'Reset' : '');
      else if (el.type === 'image') n = el.alt || '';
    }
    if (!norm(n)) n = el.getAttribute('placeholder') || '';
    if (!norm(n) && !isField(el)) n = el.innerText || el.textContent || '';
    if (!norm(n) && el.querySelector) {
      const img = el.querySelector('img[alt]');
      if (img) n = img.alt;
    }
    if (!norm(n)) n = el.getAttribute('title') || '';
    if (!norm(n)) n = el.getAttribute('name') || el.id || '';
    return clip(n);
  }

  function isDisabled(el) {
    try { if (el.matches(':disabled')) return true; } catch (e) {}
    return el.getAttribute('aria-disabled') === 'true';
  }

  function valueOf(el) {
    const t = el.localName;
    if (t === 'input') {
      if (el.type === 'checkbox' || el.type === 'radio' || ['button', 'submit', 'reset', 'image'].includes(el.type)) return undefined;
      if (el.type === 'password') return el.value ? '***' : undefined;
      return el.value ? clip(el.value) : undefined;
    }
    if (t === 'textarea') return el.value ? clip(el.value) : undefined;
    if (t === 'select') {
      const s = [...el.selectedOptions].map((o) => norm(o.text)).join(', ');
      return s ? clip(s) : undefined;
    }
    if (el.isContentEditable) {
      const s = clip(el.innerText);
      return s || undefined;
    }
    const vn = el.getAttribute('aria-valuetext') || el.getAttribute('aria-valuenow');
    return vn ? clip(vn) : undefined;
  }

  function checkedOf(el) {
    if (el.localName === 'input' && (el.type === 'checkbox' || el.type === 'radio')) return el.checked;
    const a = el.getAttribute('aria-checked') || el.getAttribute('aria-pressed') || el.getAttribute('aria-selected');
    if (a === 'true') return true;
    if (a === 'false') return false;
    return undefined;
  }

  function visible(el, r) {
    if (r.width <= 0 || r.height <= 0) return false;
    if (el.checkVisibility) return el.checkVisibility({ visibilityProperty: true, checkVisibilityCSS: true });
    const cs = el.ownerDocument.defaultView.getComputedStyle(el);
    return cs.visibility !== 'hidden' && cs.display !== 'none';
  }

  // Document-order walk through open shadow roots and same-origin iframes.
  function collect(root, ox, oy, out) {
    const doc = root.ownerDocument || root;
    const w = doc.createTreeWalker(root, 1 /* SHOW_ELEMENT */);
    let n;
    while ((n = w.nextNode())) {
      if (out.length >= 3000) return;
      if (isInteractive(n)) out.push([n, ox, oy]);
      if (n.shadowRoot) collect(n.shadowRoot, ox, oy, out);
      if (n.localName === 'iframe' || n.localName === 'frame') {
        try {
          const d = n.contentDocument;
          if (d && d.documentElement) {
            const r = n.getBoundingClientRect();
            collect(d, ox + r.left + n.clientLeft, oy + r.top + n.clientTop, out);
          }
        } catch (e) { /* cross-origin */ }
      }
    }
  }

  function refFor(el) {
    const cur = Number(el.getAttribute('data-hf-ref'));
    if (cur && refs.get(cur) === el) return cur;
    const r = nextRef++;
    refs.set(r, el);
    el.setAttribute('data-hf-ref', String(r));
    return r;
  }

  function getEl(ref) {
    const n = Number(ref);
    const el = refs.get(n);
    if (el && el.isConnected) return el;
    return document.querySelector('[data-hf-ref="' + n + '"]');
  }

  // Top-level viewport coordinates of an element's centre (adds iframe offsets).
  function centre(el) {
    const r = el.getBoundingClientRect();
    let x = r.left + r.width / 2, y = r.top + r.height / 2;
    let win = el.ownerDocument.defaultView;
    while (win && win.frameElement) {
      const f = win.frameElement, fr = f.getBoundingClientRect();
      x += fr.left + f.clientLeft;
      y += fr.top + f.clientTop;
      win = f.ownerDocument.defaultView;
    }
    return { x, y, lx: r.left + r.width / 2, ly: r.top + r.height / 2 };
  }

  const fire = (el, type) => {
    const win = el.ownerDocument.defaultView;
    const ev = type === 'input'
      ? new win.Event('input', { bubbles: true, composed: true })
      : new win.Event(type, { bubbles: true });
    el.dispatchEvent(ev);
  };

  function nativeSet(el, prop, value) {
    const win = el.ownerDocument.defaultView;
    const proto = el.localName === 'input' ? win.HTMLInputElement.prototype
      : el.localName === 'textarea' ? win.HTMLTextAreaElement.prototype
      : el.localName === 'select' ? win.HTMLSelectElement.prototype : null;
    const d = proto && Object.getOwnPropertyDescriptor(proto, prop);
    if (d && d.set) d.set.call(el, value); else el[prop] = value;
  }

  const notFound = (ref) => ({ error: 'not_found', ref });

  const api = {
    snapshot(limit) {
      for (const [r, el] of refs) if (!el.isConnected) refs.delete(r);
      const cands = [];
      collect(document, 0, 0, cands);
      const vw = innerWidth, vh = innerHeight;
      const inView = [], below = [];
      for (const [el, ox, oy] of cands) {
        let r = el.getBoundingClientRect();
        let vis = visible(el, r);
        // Visually hidden checkbox/radio with a visible label (custom styling).
        if (!vis && el.localName === 'input' && (el.type === 'checkbox' || el.type === 'radio') && el.labels) {
          for (const l of el.labels) {
            const lr = l.getBoundingClientRect();
            if (visible(l, lr)) { r = lr; vis = true; break; }
          }
        }
        if (!vis) continue;
        const top = r.top + oy, left = r.left + ox;
        const iv = top < vh && top + r.height > 0 && left < vw && left + r.width > 0;
        (iv ? inView : below).push([el, iv]);
      }
      const total = inView.length + below.length;
      const picked = inView.concat(below).slice(0, limit);
      const elements = picked.map(([el, iv]) => {
        const e = { ref: refFor(el), role: implicitRole(el), name: accName(el), kind: kindOf(el) };
        const v = valueOf(el); if (v !== undefined) e.value = v;
        const c = checkedOf(el); if (c !== undefined) e.checked = c;
        if (isDisabled(el)) e.disabled = true;
        if (el.localName === 'select') e.options = [...el.options].slice(0, 12).map((o) => clip(o.text, 40));
        e.in_viewport = iv;
        return e;
      });
      return { url: location.href, title: clip(document.title, 120), total, elements };
    },

    // Prepare a trusted mouse click: scroll into view, check enabled and hit-test.
    clickPrep(ref) {
      const el = getEl(ref);
      if (!el) return { found: false };
      if (isDisabled(el)) return { found: true, enabled: false };
      el.scrollIntoView({ block: 'center', inline: 'nearest' });
      const c = centre(el);
      const root = el.getRootNode();
      const hit = (root.elementFromPoint ? root : el.ownerDocument).elementFromPoint(c.lx, c.ly);
      let ok = !!hit && (hit === el || el.contains(hit));
      if (!ok && hit && hit.localName === 'label' && hit.control === el) ok = true;
      const r = el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) ok = false;
      return { found: true, enabled: true, hit: ok, x: c.x, y: c.y };
    },

    jsClick(ref) {
      const el = getEl(ref);
      if (!el) return { found: false };
      if (isDisabled(el)) return { found: true, enabled: false };
      if (el.focus) el.focus({ preventScroll: true });
      el.click();
      return { found: true, enabled: true };
    },

    fill(ref, text) {
      const el = getEl(ref);
      if (!el) return notFound(ref);
      if (isDisabled(el)) return { error: 'disabled' };
      el.scrollIntoView({ block: 'center', inline: 'nearest' });
      if (el.focus) el.focus({ preventScroll: true });
      const t = el.localName;
      if (t === 'textarea' || (t === 'input' && FILLABLE_INPUTS.has(el.type))) {
        if (el.readOnly) return { error: 'readonly' };
        nativeSet(el, 'value', text);
        fire(el, 'input');
        fire(el, 'change');
        return { actual: el.value };
      }
      if (el.isContentEditable) {
        const doc = el.ownerDocument, sel = doc.defaultView.getSelection(), range = doc.createRange();
        range.selectNodeContents(el);
        sel.removeAllRanges();
        sel.addRange(range);
        if (!doc.execCommand('insertText', false, text)) {
          el.textContent = text;
          fire(el, 'input');
        }
        return { actual: el.innerText.replace(/\n$/, '') };
      }
      return { error: 'not_fillable', kind: kindOf(el) };
    },

    select(ref, want) {
      const el = getEl(ref);
      if (!el) return notFound(ref);
      if (el.localName !== 'select') return { error: 'not_select', kind: kindOf(el) };
      if (isDisabled(el)) return { error: 'disabled' };
      const w = norm(want).toLowerCase();
      const opts = [...el.options];
      const txt = (o) => norm(o.text).toLowerCase();
      const o = opts.find((o) => txt(o) === w) || opts.find((o) => o.value.toLowerCase() === w)
        || opts.find((o) => txt(o).startsWith(w)) || (w && opts.find((o) => txt(o).includes(w)));
      if (!o) return { error: 'no_option', options: opts.slice(0, 30).map((o) => norm(o.text)) };
      if (o.disabled) return { error: 'option_disabled' };
      el.focus({ preventScroll: true });
      nativeSet(el, 'value', o.value);
      fire(el, 'input');
      fire(el, 'change');
      const cur = el.selectedOptions[0];
      return { expected: norm(o.text), actual: cur ? norm(cur.text) : '' };
    },

    check(ref, want) {
      const el = getEl(ref);
      if (!el) return notFound(ref);
      const isInput = el.localName === 'input';
      if (isInput && el.type !== 'checkbox' && el.type !== 'radio') return { error: 'not_checkable', kind: kindOf(el) };
      if (isDisabled(el)) return { error: 'disabled' };
      const get = () => (isInput ? el.checked : el.getAttribute('aria-checked') === 'true');
      if (get() !== want) {
        el.scrollIntoView({ block: 'center', inline: 'nearest' });
        el.click();
      }
      if (isInput && get() !== want && el.type === 'checkbox') {
        nativeSet(el, 'checked', want);
        fire(el, 'input');
        fire(el, 'change');
      }
      return { actual: get() };
    },

    readText(limit) {
      const b = document.body;
      let t = b ? b.innerText : '';
      t = t.replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
      const truncated = t.length > limit;
      return { text: truncated ? t.slice(0, limit) : t, truncated, total: t.length };
    },
  };

  Object.defineProperty(globalThis, KEY, { value: api, enumerable: false, configurable: true });
  return true;
})()
