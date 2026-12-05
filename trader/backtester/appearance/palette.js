(() => {
  const element = id => document.getElementById(id);
  const css = document.documentElement.style;
  const plane = element('plane'), hue = element('hue'), hex = element('hex');
  const scaleEntry = element('scale-value'), saveButton = element('save');
  let args, profile, mode, field, hsv, pointer, sequence = 0;
  let renderedProfile;
  const clamp = value => Math.min(1, Math.max(0, value));
  const rgb = color => [1, 3, 5].map(i => parseInt(color.slice(i, i + 2), 16));
  const toHex = channels => '#' + channels.map(c => Math.round(c).toString(16).padStart(2, '0')).join('');
  const mix = (a, b, amount) => toHex(rgb(a).map((c, i) => c * (1 - amount) + rgb(b)[i] * amount));
  const luminance = color => rgb(color).reduce((sum, channel, i) => {
    const c = channel / 255;
    return sum + (c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4) * [.2126, .7152, .0722][i];
  }, 0);
  const ratio = (a, b) => {
    const x = luminance(a), y = luminance(b);
    return (Math.max(x, y) + .05) / (Math.min(x, y) + .05);
  };
  const effective = () => ({...args.bases[mode], ...profile.colors[mode]});
  const send = (type, properties = {}) => parent.postMessage({isStreamlitMessage:true, type, ...properties}, '*');
  function commit(save = false) {
    const id = crypto.randomUUID?.() ?? (Date.now() + ':' + ++sequence);
    send('streamlit:setComponentValue', {dataType:'json', value:{id, profile, mode, field, save}});
  }
  function colorToHSV(color) {
    const [r, g, b] = rgb(color).map(c => c / 255);
    const max = Math.max(r, g, b), delta = max - Math.min(r, g, b);
    let sector = 0;
    if (delta) sector = max === r ? (g-b)/delta : max === g ? (b-r)/delta+2 : (r-g)/delta+4;
    return {h:(sector*60+360)%360, s:max ? delta/max : 0, v:max};
  }
  function hsvToColor({h, s, v}) {
    const channel = offset => {
      const k = (offset + h/60)%6;
      return 255 * (v - v*s*Math.max(0, Math.min(k, 4-k, 1)));
    };
    return toHex([channel(5), channel(3), channel(1)]);
  }
  function paint() {
    const colors = effective();
    const customized = Object.keys(profile.colors[mode]).length > 0;
    colors.tint = customized ? mix(colors.surface, colors.accent, .12) : colors.tint;
    if (customized) colors.on_accent = ratio(colors.accent, '#ffffff') > ratio(colors.accent, '#000000') ? '#ffffff' : '#000000';
    Object.entries({...colors, ...args.geometry}).forEach(([key, val]) => css.setProperty('--'+key.replaceAll('_','-'), val));
    css.setProperty('--scale', profile.scale_base * profile.scale / 10000);
    css.setProperty('--row-pad', {compact:'.2em', standard:'.4em', comfortable:'.7em'}[profile.density]);
    css.colorScheme = mode === 'oled' ? 'dark' : 'light';
    document.querySelectorAll('[data-role]').forEach(button => {
      button.setAttribute('aria-pressed', button.dataset.role === field);
      button.firstElementChild.style.background = colors[button.dataset.role];
    });
    document.querySelectorAll('[data-mode]').forEach(button => button.setAttribute('aria-pressed', button.dataset.mode === mode));
    hue.value = Math.round(hsv.h) % 360;
    css.setProperty('--hue', hsv.h);
    element('dot').style.left = hsv.s * 100 + '%';
    element('dot').style.top = (1-hsv.v) * 100 + '%';
    if (document.activeElement !== hex) hex.value = colors[field].toUpperCase();
    const warning = element('contrast');
    const weak = ['foreground', 'muted'].some(role =>
      ['background', 'surface'].some(bg => ratio(colors[role], colors[bg]) < 4.5));
    warning.hidden = !weak;
    warning.textContent = weak ? '部分文字與背景對比偏低，建議調亮或調暗文字。' : '';
    element('scale').value = profile.scale;
    if (document.activeElement !== scaleEntry) scaleEntry.value = profile.scale;
    element('density').value = profile.density;
    element('editor_font').value = profile.editor_font;
    element('editor_font-value').value = profile.editor_font + ' px';
    element('code').style.fontSize = profile.editor_font + 'px';
  }
  function resetPicker() {
    hsv = colorToHSV(effective()[field]);
    hex.value = effective()[field].toUpperCase();
    paint();
  }
  function previewColor() {
    profile.colors[mode][field] = hsvToColor(hsv);
    paint();
  }
  function updatePlane(event) {
    const rect = plane.getBoundingClientRect();
    hsv.s = clamp((event.clientX-rect.left)/rect.width);
    hsv.v = clamp(1-(event.clientY-rect.top)/rect.height);
    previewColor();
  }
  plane.addEventListener('pointerdown', event => {
    if (event.button !== 0 || pointer !== undefined) return;
    pointer = event.pointerId;
    plane.setPointerCapture(pointer);
    updatePlane(event);
  });
  plane.addEventListener('pointermove', event => { if (event.pointerId === pointer) updatePlane(event); });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    plane.addEventListener(type, event => {
      if (event.pointerId !== pointer) return;
      pointer = undefined;
      commit();
    });
  }
  plane.addEventListener('keydown', event => {
    const axis = {ArrowLeft:['s',-.02], ArrowRight:['s',.02], ArrowDown:['v',-.02], ArrowUp:['v',.02]}[event.key];
    if (!axis) return;
    event.preventDefault();
    hsv[axis[0]] = clamp(hsv[axis[0]] + axis[1]);
    previewColor();
  });
  plane.addEventListener('keyup', event => { if (event.key.startsWith('Arrow')) commit(); });
  hue.addEventListener('input', () => {
    hsv.h = Number(hue.value);
    if (hsv.s === 0 || hsv.v === 0) { hsv.s = .65; hsv.v = .8; }
    previewColor();
  });
  hue.addEventListener('change', () => commit());
  hex.addEventListener('input', () => {
    if (!hex.validity.valid || !hex.value) return;
    profile.colors[mode][field] = hex.value.toLowerCase();
    hsv = colorToHSV(hex.value);
    paint();
  });
  hex.addEventListener('change', () => { if (hex.validity.valid && hex.value) commit(); else resetPicker(); });
  hex.addEventListener('keydown', event => { if (event.key === 'Enter') hex.blur(); });
  for (const id of ['scale', 'editor_font']) {
    const control = element(id);
    control.addEventListener('input', () => { profile[id] = Number(control.value); paint(); });
    control.addEventListener('change', () => commit());
  }
  function applyScaleEntry() {
    const previous = profile.scale;
    const value = scaleEntry.valueAsNumber;
    if (Number.isFinite(value)) {
      profile.scale = Math.max(Number(scaleEntry.min), Math.min(Number(scaleEntry.max), Math.round(value * 10) / 10));
    }
    scaleEntry.value = profile.scale;
    paint();
    return profile.scale !== previous;
  }
  scaleEntry.addEventListener('blur', event => {
    if (applyScaleEntry() && event.relatedTarget !== saveButton) commit();
  });
  scaleEntry.addEventListener('keydown', event => {
    if (event.key === 'Enter') {
      event.preventDefault();
      const changed = applyScaleEntry();
      scaleEntry.blur();
      if (changed) commit();
    }
  });
  element('density').addEventListener('change', event => { profile.density = event.target.value; paint(); commit(); });
  element('reset').addEventListener('click', () => { profile.colors[mode] = {}; resetPicker(); commit(); });
  saveButton.addEventListener('click', () => commit(true));
  document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => {
    mode = button.dataset.mode;
    resetPicker();
  }));
  window.addEventListener('message', event => {
    if (event.source !== parent || event.data.type !== 'streamlit:render') return;
    args = event.data.args;
    const incoming = JSON.stringify(args.profile);
    if (incoming !== renderedProfile && pointer === undefined) {
      profile = structuredClone(args.profile);
      renderedProfile = incoming;
    }
    if (pointer !== undefined) return;
    mode ??= args.mode;
    field ??= args.field;
    if (!element('swatches').children.length) {
      for (const [key, label] of Object.entries(args.roles)) {
        const button = document.createElement('button');
        button.className = 'swatch';
        button.type = 'button';
        button.dataset.role = key;
        button.textContent = label;
        button.append(document.createElement('span'));
        button.addEventListener('click', () => { field = key; resetPicker(); });
        element('swatches').append(button);
      }
    }
    resetPicker();
  });
  new ResizeObserver(() => send('streamlit:setFrameHeight', {height:Math.ceil(document.body.getBoundingClientRect().height)})).observe(document.body);
  send('streamlit:componentReady', {apiVersion:1});
})();
