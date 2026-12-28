/* AI 학회 페이지: 분야 필터, 표 정렬, 비교 그래프, 링크로 카드 열기.
   표와 카드는 빌드 때 만들어져 있어 이 파일이 없어도 읽을 수 있다. */
(() => {
  const root = document.getElementById('conferences');
  if (!root) return;

  const SVG = 'http://www.w3.org/2000/svg';
  const MAX = 6;
  const FORMAT = new Intl.NumberFormat('ko-KR');
  const series = JSON.parse(document.getElementById('conf-data').textContent)
    .filter((item) => item.points.length > 1);
  const byId = new Map(series.map((item) => [item.id, item]));

  const el = (name, attrs = {}, text) => {
    const node = document.createElement(name);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const svg = (name, attrs = {}, text) => {
    const node = document.createElementNS(SVG, name);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  };

  /* ---- 링크로 카드 열기 ---- */
  const openFromHash = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    const card = id && document.getElementById(id);
    if (!card?.classList.contains('conf-card')) return;
    if (card.closest('[data-field]').hidden) filter('');
    card.open = true;
    requestAnimationFrame(() => card.scrollIntoView({ block: 'start' }));
  };
  root.addEventListener('click', (event) => {
    const link = event.target.closest('a[href^="#"]');
    if (link && link.getAttribute('href') === location.hash) openFromHash();
  });
  window.addEventListener('hashchange', openFromHash);

  /* ---- 분야 필터 ---- */
  const chips = document.getElementById('conf-filter');
  const rows = [...document.querySelectorAll('#conf-overview tbody tr')];
  function filter(field) {
    chips.querySelectorAll('button').forEach((chip) => {
      chip.setAttribute('aria-pressed', String(chip.dataset.field === field));
    });
    [...rows, ...document.querySelectorAll('.conf-group')].forEach((node) => {
      node.hidden = Boolean(field) && node.dataset.field !== field;
    });
  }
  chips.hidden = false;
  chips.addEventListener('click', (event) => {
    const chip = event.target.closest('button');
    if (chip) filter(chip.dataset.field);
  });

  /* ---- 표 정렬 ---- */
  const body = document.querySelector('#conf-overview tbody');
  document.querySelectorAll('#conf-overview thead th').forEach((head) => {
    const button = el('button', { type: 'button' }, head.textContent);
    head.replaceChildren(button);
    button.addEventListener('click', () => {
      const { key } = head.dataset;
      const text = key === 'name';
      const first = text || key === 'since' ? 'ascending' : 'descending';
      const other = first === 'ascending' ? 'descending' : 'ascending';
      const order = head.getAttribute('aria-sort') === first ? other : first;
      document.querySelectorAll('#conf-overview thead th').forEach((node) => node.removeAttribute('aria-sort'));
      head.setAttribute('aria-sort', order);
      const sign = order === 'ascending' ? 1 : -1;
      rows.sort((a, b) => {
        const [x, y] = [a.dataset[key], b.dataset[key]];
        if (text) return sign * x.localeCompare(y);
        if (!x || !y) return Number(!x) - Number(!y); // 값이 없는 학회는 늘 아래
        return sign * (Number(x) - Number(y));
      });
      body.append(...rows);
    });
  });

  /* ---- 비교 그래프 ---- */
  // 색 자리는 고를 때 받아 뺄 때까지 유지한다. 다른 학회를 빼도 색이 바뀌지 않는다.
  const slots = new Map();
  const picker = document.getElementById('conf-picker');
  const status = document.getElementById('conf-picker-status');
  const legend = document.getElementById('conf-legend');
  const charts = [...document.querySelectorAll('.conf-chart')];
  const color = (id) => `var(--conf-series-${slots.get(id) + 1})`;
  const label = (metric, value) => (metric === 'rate' ? `${value.toFixed(1)}%` : FORMAT.format(value));

  const take = (id) => {
    const used = new Set(slots.values());
    slots.set(id, [...Array(MAX).keys()].find((slot) => !used.has(slot)));
  };
  ['neurips', 'icml', 'iclr', 'cvpr', 'aaai'].filter((id) => byId.has(id)).forEach(take);

  series.forEach((item) => {
    const button = el('button', { type: 'button', 'data-id': item.id }, item.name);
    button.addEventListener('click', () => {
      if (slots.has(item.id)) {
        if (slots.size === 1) { status.textContent = '한 곳은 남겨 두어야 합니다.'; return; }
        slots.delete(item.id);
      } else if (slots.size >= MAX) {
        status.textContent = `최대 ${MAX}곳까지 비교할 수 있습니다. 다른 학회를 먼저 빼 주세요.`;
        return;
      } else {
        take(item.id);
      }
      status.textContent = '';
      render();
    });
    picker.append(button);
  });

  const niceStep = (max, count) => {
    const raw = max / count;
    const power = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 2.5, 5, 10].map((n) => n * power).find((step) => step >= raw);
  };

  // 끝 이름표가 겹치지 않게 위에서부터 밀어낸다.
  const spread = (labels, gap, bottom) => {
    labels.sort((a, b) => a.y - b.y);
    labels.forEach((item, i) => { if (i) item.y = Math.max(item.y, labels[i - 1].y + gap); });
    for (let i = labels.length - 1, limit = bottom; i >= 0; i -= 1, limit -= gap) {
      labels[i].y = Math.min(labels[i].y, limit);
    }
    return labels;
  };

  const draw = (box) => {
    const { metric } = box.dataset;
    const picked = [...slots.keys()].map((id) => ({
      ...byId.get(id), points: byId.get(id).points.filter((point) => point[metric] != null),
    }));
    const width = Math.max(280, box.clientWidth);
    const height = 280;
    const pad = { top: 12, right: 68, bottom: 26, left: metric === 'rate' ? 34 : 50 };
    const years = [...new Set(picked.flatMap((item) => item.points.map((point) => point.year)))].sort();
    const [from, to] = [years[0], years[years.length - 1]];
    const top = Math.max(...picked.flatMap((item) => item.points.map((point) => point[metric])));
    const step = niceStep(top, 4);
    const max = Math.ceil(top / step) * step;
    const x = (year) => pad.left + ((year - from) / Math.max(1, to - from)) * (width - pad.left - pad.right);
    const y = (value) => height - pad.bottom - (value / max) * (height - pad.top - pad.bottom);

    const name = metric === 'rate' ? '채택률' : '제출 논문 수';
    const canvas = svg('svg', {
      viewBox: `0 0 ${width} ${height}`, width, height, tabindex: 0, role: 'img',
      'aria-label': `${picked.map((item) => item.name).join(', ')}의 ${from}년부터 ${to}년까지 ${name}. 방향키로 해를 옮긴다.`,
    });
    for (let value = 0; value <= max + step / 2; value += step) {
      canvas.append(
        svg('line', { class: 'conf-grid', x1: pad.left, x2: width - pad.right, y1: y(value), y2: y(value) }),
        svg('text', { class: 'conf-axis', x: pad.left - 8, y: y(value) + 4, 'text-anchor': 'end' }, FORMAT.format(value)),
      );
    }
    const every = Math.ceil((to - from + 1) / Math.max(3, Math.floor((width - pad.left - pad.right) / 44)));
    for (let year = to; year >= from; year -= every) {
      canvas.append(svg('text', { class: 'conf-axis', x: x(year), y: height - 6, 'text-anchor': 'middle' }, year));
    }

    const cross = svg('line', { class: 'conf-cross', y1: pad.top, y2: height - pad.bottom, visibility: 'hidden' });
    canvas.append(cross);
    const ends = picked.map((item) => {
      const stroke = `stroke:${color(item.id)}`;
      canvas.append(svg('path', {
        class: 'conf-line', style: stroke,
        d: item.points.map((point, i) => `${i ? 'L' : 'M'}${x(point.year)},${y(point[metric])}`).join(''),
      }));
      item.points.forEach((point) => canvas.append(svg('circle', {
        class: 'conf-dot', style: `fill:${color(item.id)}`, cx: x(point.year), cy: y(point[metric]), r: 4,
        'data-year': point.year,
      })));
      const last = item.points[item.points.length - 1];
      return { name: item.name, id: item.id, x: x(last.year), y: y(last[metric]) };
    });
    spread(ends, 15, height - pad.bottom).forEach((end) => {
      const left = width - pad.right + 10;
      canvas.append(
        svg('line', { class: 'conf-line', style: `stroke:${color(end.id)}`, x1: left, x2: left + 8, y1: end.y, y2: end.y }),
        svg('text', { class: 'conf-end', x: left + 12, y: end.y + 4 }, end.name),
      );
    });

    const tip = el('div', { class: 'conf-tip', hidden: '' });
    let current = null;
    const hide = () => {
      current = null;
      tip.hidden = true;
      cross.setAttribute('visibility', 'hidden');
      canvas.querySelectorAll('.is-on').forEach((dot) => dot.classList.remove('is-on'));
    };
    const show = (year) => {
      current = year;
      cross.setAttribute('x1', x(year));
      cross.setAttribute('x2', x(year));
      cross.setAttribute('visibility', 'visible');
      canvas.querySelectorAll('.conf-dot').forEach((dot) => dot.classList.toggle('is-on', Number(dot.dataset.year) === year));
      const lines = picked
        .map((item) => ({ item, point: item.points.find((point) => point.year === year) }))
        .filter(({ point }) => point)
        .sort((a, b) => b.point[metric] - a.point[metric])
        .map(({ item, point }) => {
          const line = el('div');
          line.append(el('i', { style: `background:${color(item.id)}` }), el('strong', {}, label(metric, point[metric])), el('span', {}, item.name));
          return line;
        });
      tip.replaceChildren(el('b', {}, `${year}년`), ...lines);
      tip.hidden = false;
      const half = tip.offsetWidth / 2;
      tip.style.left = `${Math.min(Math.max(x(year), half), width - half)}px`;
    };
    canvas.addEventListener('pointermove', (event) => {
      const at = event.clientX - canvas.getBoundingClientRect().left;
      show(years.reduce((best, year) => (Math.abs(x(year) - at) < Math.abs(x(best) - at) ? year : best)));
    });
    canvas.addEventListener('pointerleave', hide);
    canvas.addEventListener('blur', hide);
    canvas.addEventListener('focus', () => show(to));
    canvas.addEventListener('keydown', (event) => {
      const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (event.key === 'Escape') hide();
      if (!move) return;
      event.preventDefault();
      const at = current === null ? years.length - 1 : years.indexOf(current) + move;
      show(years[Math.min(Math.max(at, 0), years.length - 1)]);
    });
    box.replaceChildren(canvas, tip);
  };

  function render() {
    picker.querySelectorAll('button').forEach((button) => {
      const on = slots.has(button.dataset.id);
      button.setAttribute('aria-pressed', String(on));
      button.style.setProperty('--conf-pick', on ? color(button.dataset.id) : 'transparent');
    });
    legend.replaceChildren(...[...slots.keys()].map((id) => {
      const key = el('span');
      key.append(el('i', { style: `background:${color(id)}` }), byId.get(id).name);
      return key;
    }));
    charts.forEach(draw);
  }

  document.getElementById('conf-compare').hidden = false;
  render();
  let drawn = charts[0].clientWidth;
  new ResizeObserver(() => {
    if (charts[0].clientWidth === drawn) return;
    drawn = charts[0].clientWidth;
    charts.forEach(draw);
  }).observe(charts[0]);
  openFromHash();
})();
