(() => {
  'use strict';

  const root = document.getElementById('knowledge-graph');
  const dataElement = document.getElementById('graph-data');
  if (!root || !dataElement) return;

  /* ---------------------------------------------------------------- */
  /* 주제 분류. 주제를 더하거나 규칙을 바꿀 때는 이 부분만 고친다.      */
  /* ---------------------------------------------------------------- */
  const TOPICS = [
    { id: 'diffusion', label: '확산 생성', color: '#5b7fd6' },
    { id: 'autoregressive', label: '자기회귀 생성', color: '#3f9fc4' },
    { id: 'flow-gan-vae', label: 'Flow·GAN·VAE', color: '#7a6fd0' },
    { id: 'editing', label: '이미지 편집', color: '#b56bc2' },
    { id: '3d', label: '3D 생성·장면', color: '#e0823d' },
    { id: 'lidar', label: '점군·LiDAR', color: '#c9992e' },
    { id: 'representation', label: '표현학습', color: '#4ba36b' },
    { id: 'recognition', label: '인식', color: '#8aa63c' },
    { id: 'restoration', label: '영상 복원', color: '#d9667b' },
    { id: 'llm', label: 'LLM·생성 일반', color: '#d2574c' },
    { id: 'efficiency', label: '효율·검색', color: '#a5764f' },
    { id: 'web', label: '프런트엔드·백엔드', color: '#2fa79b' },
    { id: 'infra', label: '컨테이너·Kubernetes', color: '#3b8fb0' },
    { id: 'llm-apps', label: 'LLM·Spring AI', color: '#5f9e55' },
    { id: 'data', label: '데이터·개발 기초', color: '#8d7bb8' },
    { id: 'notes', label: '개발·학습 기록', color: '#8a8f99' },
    { id: 'other', label: '기타 논문', color: '#a3a3a8' },
  ];
  const SKALA_TOPICS = {
    Infra: 'infra', Backend: 'web', Frontend: 'web', Fullstack: 'web', Database: 'web',
    GenAI: 'llm-apps', LLM: 'llm-apps',
  };
  const TASK_TOPICS = {
    editing: 'editing', representation: 'representation', recognition: 'recognition',
    restoration: 'restoration', efficiency: 'efficiency', retrieval: 'efficiency',
  };
  const FAMILY_TOPICS = { diffusion: 'diffusion', autoregressive: 'autoregressive', flow: 'flow-gan-vae', gan: 'flow-gan-vae', vae: 'flow-gan-vae', ebm: 'flow-gan-vae' };
  // 라이브러리에 아직 없는 논문은 태그로 추정한다. 위에서부터 먼저 맞는 것을 쓴다.
  const TAG_TOPICS = [
    [/lidar|point-cloud|autonomous-driving/, 'lidar'],
    [/image-editing|inversion/, 'editing'],
    [/3d|gaussian-splatting|nerf|novel-view/, '3d'],
    [/restoration|dehazing|deraining|super-resolution/, 'restoration'],
    [/flow|\bgan\b|\bvae\b|autoencoder/, 'flow-gan-vae'],
    [/diffusion/, 'diffusion'],
    [/autoregressive/, 'autoregressive'],
    [/\bllm|language-model|reasoning|prompt|reinforcement/, 'llm'],
    [/rag|retrieval|efficien|quantization|kv-cache/, 'efficiency'],
    [/object-detection|segmentation|re-identification|classification/, 'recognition'],
    [/representation|self-supervised|transformer|attention/, 'representation'],
  ];

  const libraryElement = document.getElementById('graph-library');
  const library = new Map(
    (libraryElement ? JSON.parse(libraryElement.textContent) : [])
      .map(([url, task, family]) => [decode(url), { task, family }]),
  );

  function topicOf(post) {
    const [major, minor] = post.categories;
    if (major === 'SKALA') return SKALA_TOPICS[minor] ?? 'data';
    if (major !== 'AI' || minor !== 'Paper Review') return 'notes';
    const entry = library.get(decode(post.id));
    const tagText = post.tags.join(' ');
    if (!entry) return TAG_TOPICS.find(([pattern]) => pattern.test(tagText))?.[1] ?? 'other';
    if (entry.task === '3d') {
      return !entry.family && /lidar|autonomous|point-cloud|segmentation|detection|weather/.test(tagText) ? 'lidar' : '3d';
    }
    if (entry.task === 'generation') return FAMILY_TOPICS[entry.family] ?? 'llm';
    return TASK_TOPICS[entry.task] ?? 'other';
  }

  /* ---------------------------------------------------------------- */
  /* 데이터                                                            */
  /* ---------------------------------------------------------------- */
  const listOf = (value) => (Array.isArray(value) ? value : []);
  const posts = JSON.parse(dataElement.textContent).map((raw) => {
    const post = {
      ...raw,
      slug: raw.id.split('/').filter(Boolean).at(-1),
      categories: listOf(raw.categories),
      tags: [...new Set(listOf(raw.tags))],
      // 검색용 제목 "DDIM 논문 리뷰: …"의 앞부분이 그래프에서 쓰기 좋은 짧은 이름이다.
      short: raw.seo?.includes(' 논문 리뷰') ? raw.seo.split(' 논문 리뷰')[0] : raw.title.replace(/^\[[^\]]*\]\s*/, ''),
      neighbors: new Map(),
    };
    post.topic = topicOf(post);
    return post;
  });
  const topicsById = new Map(TOPICS.map((topic) => [topic.id, { ...topic, posts: [] }]));
  posts.forEach((post) => topicsById.get(post.topic).posts.push(post));
  const topics = [...topicsById.values()].filter((topic) => topic.posts.length);

  const postsById = new Map(posts.map((post) => [post.id, post]));
  const postsByAlias = new Map();
  for (const post of posts) {
    for (const alias of [post.title, post.url, post.id, post.slug]) postsByAlias.set(normalize(alias), post);
  }

  // 직접 연결만 선으로 잇는다. 공통 태그는 글이 늘수록 거의 모든 쌍을 잇게 되므로
  // 선으로 그리지 않고, 글을 골랐을 때 '비슷한 글' 목록에만 쓴다.
  let linkTotal = 0;
  function connect(a, b, reasonForA, reasonForB) {
    if (!a || !b || a === b) return;
    if (!a.neighbors.has(b)) {
      a.neighbors.set(b, new Set());
      b.neighbors.set(a, new Set());
      linkTotal += 1;
    }
    a.neighbors.get(b).add(reasonForA);
    b.neighbors.get(a).add(reasonForB);
  }
  for (const post of posts) {
    listOf(post.links).forEach((id) => connect(post, postsById.get(id), '본문 참조', '백링크'));
    listOf(post.related).forEach((alias) => connect(post, postsByAlias.get(normalize(alias)), '관련 글 지정', '관련 글 지정'));
  }

  const tagFrequency = new Map();
  for (const post of posts) {
    for (const tag of post.tags) tagFrequency.set(tag, (tagFrequency.get(tag) ?? 0) + 1);
  }
  const tagWeight = (tag) => Math.log((posts.length + 1) / (tagFrequency.get(tag) + 1));
  // 다섯 편 중 한 편 넘게 붙은 태그는 비슷한 글을 가리는 데 도움이 되지 않는다.
  const isTelling = (tag) => tagFrequency.get(tag) <= posts.length / 5;

  /* ---------------------------------------------------------------- */
  /* 화면 상태                                                         */
  /* ---------------------------------------------------------------- */
  const $ = (id) => document.getElementById(id);
  const svg = $('graph-canvas');
  const viewport = $('graph-viewport');
  const edgeLayer = $('graph-edges');
  const nodeLayer = $('graph-nodes');
  const labelLayer = $('graph-labels');
  const detail = $('graph-detail');
  const searchInput = $('graph-search');
  const tagSelect = $('graph-tag');
  const topicChips = $('graph-topics');
  const path = $('graph-path');
  const pathTitle = $('graph-path-title');
  const help = $('graph-help');
  const zoomControls = root.querySelector('.graph-zoom');
  const ns = 'http://www.w3.org/2000/svg';
  const RESULT_LIMIT = 20;
  const NEIGHBOR_LIMIT = 12;
  const SIMILAR_LIMIT = 8;
  const LABEL_SIZE = 11;

  let topicId = null;      // null이면 주제 지도
  let selected = null;     // 고른 글
  let nodes = [];          // 지금 화면의 원. 지도에서는 주제, 펼친 화면에서는 글
  let edges = [];
  let matches = null;      // 검색·태그에 맞는 글. 조건이 없으면 null
  let transform = { x: 0, y: 0, scale: 1 };
  let pan = null;
  let hovered = null;
  let focused = null;
  let lastClick = { node: null, time: -Infinity };
  let viewMoved = false;
  let canvasSize = { width: 0, height: 0 };

  [...tagFrequency].filter(([, count]) => count > 1)
    .sort(([a], [b]) => a.localeCompare(b))
    .forEach(([tag, count]) => tagSelect.add(new Option(`#${tag} (${count})`, tag)));

  function normalize(value) {
    return String(value ?? '').trim().toLocaleLowerCase();
  }

  function decode(value) {
    try { return decodeURIComponent(value); } catch { return value; }
  }

  function svgElement(name, attributes = {}, text) {
    const element = document.createElementNS(ns, name);
    Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
    if (text != null) element.textContent = text;
    return element;
  }

  function truncate(text, maxLength) {
    return text.length > maxLength ? `${text.slice(0, maxLength - 1)}…` : text;
  }

  function escapeHtml(value) {
    return String(value ?? '')
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#039;');
  }

  /* ---------------------------------------------------------------- */
  /* 배치. 난수 없이 한 번에 계산해 같은 글이면 늘 같은 자리에 놓인다.  */
  /* ---------------------------------------------------------------- */
  function layout(items, links, { distance, gap, repulsion, aspect, steps, shift = 0 }) {
    const golden = Math.PI * (3 - Math.sqrt(5));
    const spread = Math.max(...items.map((item) => item.radius)) + gap;
    items.forEach((item, index) => {
      const slot = (index + shift) % items.length;
      const r = spread * Math.sqrt(slot + 0.5);
      Object.assign(item, { x: Math.cos(slot * golden) * r * Math.sqrt(aspect), y: Math.sin(slot * golden) * r / Math.sqrt(aspect), vx: 0, vy: 0 });
    });
    for (let step = 0; step < steps; step += 1) {
      const alpha = Math.max(0.03, 1 - step / steps);
      for (let i = 0; i < items.length; i += 1) {
        for (let j = i + 1; j < items.length; j += 1) {
          const a = items[i];
          const b = items[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const d = Math.max(Math.hypot(dx, dy), 1);
          const force = (repulsion * alpha) / (d * d);
          a.vx -= (dx / d) * force; a.vy -= (dy / d) * force;
          b.vx += (dx / d) * force; b.vy += (dy / d) * force;
          const overlap = a.radius + b.radius + gap - d;
          if (overlap > 0) {
            a.x -= (dx / d) * overlap / 2; a.y -= (dy / d) * overlap / 2;
            b.x += (dx / d) * overlap / 2; b.y += (dy / d) * overlap / 2;
          }
        }
      }
      for (const { source, target, strength } of links) {
        const dx = target.x - source.x;
        const dy = target.y - source.y;
        const d = Math.max(Math.hypot(dx, dy), 1);
        const pull = (d - source.radius - target.radius - distance) * 0.05 * strength * alpha;
        source.vx += (dx / d) * pull; source.vy += (dy / d) * pull;
        target.vx -= (dx / d) * pull; target.vy -= (dy / d) * pull;
      }
      for (const item of items) {
        item.vx = (item.vx - item.x * 0.012 * alpha / aspect) * 0.8;
        item.vy = (item.vy - item.y * 0.012 * alpha * aspect) * 0.8;
        item.x += item.vx;
        item.y += item.vy;
      }
    }
  }

  /** 선이 관계없는 원 뒤를 지나거나 다른 선과 엇갈리는 정도. 작을수록 읽기 쉽다. */
  function tangle(items, links) {
    let score = 0;
    const side = (a, b, c) => Math.sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
    links.forEach(({ source: a, target: b }, index) => {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const length = dx * dx + dy * dy || 1;
      score += Math.sqrt(length) / 400;
      for (const item of items) {
        if (item === a || item === b) continue;
        const t = Math.max(0, Math.min(1, ((item.x - a.x) * dx + (item.y - a.y) * dy) / length));
        if (Math.hypot(a.x + dx * t - item.x, a.y + dy * t - item.y) < item.radius + 4) score += 4;
      }
      for (const { source: c, target: d } of links.slice(index + 1)) {
        if (a === c || a === d || b === c || b === d) continue;
        if (side(a, b, c) !== side(a, b, d) && side(c, d, a) !== side(c, d, b)) score += 1;
      }
    });
    return score;
  }

  function canvasAspect() {
    const { width, height } = svg.getBoundingClientRect();
    return width && height ? Math.min(2, Math.max(0.6, (width - panelWidth()) / height)) : 1.4;
  }

  /* ---------------------------------------------------------------- */
  /* 그리기                                                            */
  /* ---------------------------------------------------------------- */
  function buildMap() {
    nodes = [...topics].sort((a, b) => b.posts.length - a.posts.length)
      .map((topic) => ({ topic, radius: Math.max(44, 22 + Math.sqrt(topic.posts.length) * 7) }));
    const nodeOf = new Map(nodes.map((node) => [node.topic.id, node]));
    const weights = new Map();
    for (const post of posts) {
      for (const neighbor of post.neighbors.keys()) {
        if (post.topic >= neighbor.topic) continue;  // 양쪽에 저장된 연결을 한 번만 센다.
        const key = `${post.topic} ${neighbor.topic}`;
        weights.set(key, (weights.get(key) ?? 0) + 1);
      }
    }
    const links = [...weights].map(([key, weight]) => {
      const [a, b] = key.split(' ');
      return { source: nodeOf.get(a), target: nodeOf.get(b), weight };
    }).sort((a, b) => b.weight - a.weight);
    // 주제마다 가장 강한 연결 두 개만 남긴다. 모두 그리면 다시 그물이 된다.
    const kept = new Set();
    for (const node of nodes) {
      links.filter((link) => link.source === node || link.target === node).slice(0, 2).forEach((link) => kept.add(link));
    }
    edges = [...kept];
    edges.forEach((edge) => { edge.strength = Math.min(1, 0.25 + edge.weight / 60); });
    for (const edge of edges) {
      edge.element = svgElement('line', { class: 'graph-edge', 'stroke-width': 1 + Math.sqrt(edge.weight) * 0.8 });
      edge.element.append(svgElement('title', {}, `${edge.source.topic.label} – ${edge.target.topic.label}: 직접 연결 ${edge.weight}개`));
    }
    for (const node of nodes) {
      const { topic, radius } = node;
      const group = svgElement('g', { class: 'graph-node graph-topic', role: 'button', tabindex: '0' });
      group.style.setProperty('--topic', topic.color);
      group.append(svgElement('circle', { class: 'graph-topic__base', r: radius }), svgElement('circle', { class: 'graph-topic__fill', r: radius }));
      const lines = topic.label.length > 6 && topic.label.includes('·')
        ? topic.label.split('·').map((part, index, all) => (index < all.length - 1 ? `${part}·` : part))
        : [topic.label];
      const merged = lines.length > 2 ? [lines.slice(0, -1).join(''), lines.at(-1)] : lines;
      const text = svgElement('text', { class: 'graph-topic__label', 'aria-hidden': 'true' });
      const top = -(merged.length * 17) / 2 + 6;
      merged.forEach((line, index) => text.append(svgElement('tspan', { x: 0, y: top + index * 17 }, line)));
      node.countText = svgElement('tspan', { class: 'graph-topic__count', x: 0, y: top + merged.length * 17 + 1 });
      text.append(node.countText);
      group.append(text);
      node.element = group;
      node.text = text;
      node.lines = merged.length + 1;
    }
  }

  /** 지도의 원을 놓는다. 패널이 열리면 남은 폭에 맞춰 다시 놓아 글자가 작아지지 않게 한다. */
  const mapPlaces = new Map();
  function placeMap() {
    const area = freeArea();
    const key = `${Math.round(area.width / 60)} ${Math.round(area.height / 60)}`;
    if (!mapPlaces.has(key)) mapPlaces.set(key, solveMap(area));
    nodes.forEach((node, index) => Object.assign(node, mapPlaces.get(key)[index]));
  }

  function solveMap({ width, height }) {
    // 시작 순서를 바꿔 가며 배치해 보고, 선이 덜 얽히면서 화면을 크게 쓰는 것을 고른다.
    const narrow = width < 520;
    const aspect = Math.min(2, Math.max(0.5, width / height));
    const options = { distance: narrow ? 8 : 34, gap: narrow ? 8 : 20, repulsion: narrow ? 1500 : 5200, aspect, steps: 260 };
    let best = { score: Infinity };
    for (let shift = 0; shift < nodes.length; shift += 1) {
      layout(nodes, edges, { ...options, shift });
      const box = boundsOf(nodes);
      const shrink = Math.max((box.right - box.left) / width, (box.bottom - box.top) / height);
      const score = tangle(nodes, edges) + shrink * (narrow ? 60 : 15);
      if (score < best.score) best = { score, places: nodes.map(({ x, y }) => ({ x, y })) };
    }
    return best.places;
  }

  function drawPositions() {
    for (const { source, target, element } of edges) {
      element.setAttribute('x1', source.x); element.setAttribute('y1', source.y);
      element.setAttribute('x2', target.x); element.setAttribute('y2', target.y);
    }
    for (const node of nodes) {
      const place = `translate(${node.x.toFixed(1)} ${node.y.toFixed(1)})`;
      node.element.setAttribute('transform', place);
      node.label?.setAttribute('transform', place);
    }
  }

  function buildTopic(topic) {
    nodes = topic.posts.map((post) => ({ post, radius: 0, element: null }));
    const nodeOf = new Map(nodes.map((node) => [node.post, node]));
    edges = [];
    for (const node of nodes) {
      node.inner = 0;
      for (const neighbor of node.post.neighbors.keys()) {
        const target = nodeOf.get(neighbor);
        if (!target) continue;
        node.inner += 1;
        if (nodes.indexOf(node) < nodes.indexOf(target)) edges.push({ source: node, target });
      }
    }
    nodes.forEach((node) => { node.radius = Math.min(4.5 + Math.sqrt(node.inner) * 1.3, 13); });
    nodes.sort((a, b) => b.inner - a.inner || a.post.title.localeCompare(b.post.title));
    edges.forEach((edge) => { edge.strength = 1 / Math.sqrt(Math.min(edge.source.inner, edge.target.inner)); });
    layout(nodes, edges, { distance: 34, gap: 16, repulsion: 900, aspect: canvasAspect(), steps: 320 });

    for (const edge of edges) edge.element = svgElement('line', { class: 'graph-edge', 'stroke-width': 1 });
    for (const node of nodes) {
      const group = svgElement('g', { class: 'graph-node graph-post', role: 'button', tabindex: '0', 'aria-label': `${node.post.title} 글 선택` });
      node.label = svgElement('text', { class: 'graph-node-label', y: node.radius + 1, dy: '1.1em', 'aria-hidden': 'true' }, truncate(node.post.short, 26));
      group.append(svgElement('circle', { r: node.radius, fill: topic.color }), svgElement('title', {}, node.post.title));
      node.element = group;
    }
  }

  function render() {
    hovered = null;
    focused = null;
    viewMoved = false;
    lastClick = { node: null, time: -Infinity };
    const topic = topicsById.get(topicId);
    if (topic) buildTopic(topic);
    else buildMap();

    nodes.forEach(bindNode);
    edgeLayer.replaceChildren(...edges.map((edge) => edge.element));
    nodeLayer.replaceChildren(...nodes.map((node) => node.element));
    // 제목은 원보다 위에 그려야 옆 글의 원에 가려지지 않는다.
    labelLayer.replaceChildren(...nodes.filter((node) => node.label).map((node) => node.label));
    viewport.classList.toggle('is-map', !topic);
    // 화면이 바뀔 때만 짧게 나타나는 효과를 다시 건다.
    viewport.classList.remove('is-entering');
    void viewport.getBoundingClientRect();
    viewport.classList.add('is-entering');
    if (topic) {
      viewport.style.setProperty('--label-size', `${LABEL_SIZE}px`);
      nodes.forEach((node) => { node.labelWidth = node.label.getComputedTextLength(); });
    }

    for (const node of nodes) {
      if (!node.topic) continue;
      const widest = Math.max(...[...node.text.children].slice(0, -1).map((line) => line.getComputedTextLength()), 1);
      node.textLimit = Math.min((node.radius * 1.8) / widest, (node.radius * 1.5) / (node.lines * 17));
    }

    path.hidden = !topic;
    pathTitle.textContent = topic ? `${topic.label} · ${topic.posts.length}편` : '';
    $('graph-post-count').textContent = (topic ? topic.posts : posts).length.toLocaleString('ko-KR');
    $('graph-edge-count').textContent = (topic ? edges.length : linkTotal).toLocaleString('ko-KR');
    help.textContent = topic
      ? '글을 누르면 연결 정보 · 두 번 누르면 글로 이동 · 휠로 확대하면 제목이 더 보입니다 · Esc로 전체 주제'
      : '주제를 누르면 글이 펼쳐집니다 · 원이 클수록 글이 많고, 선이 굵을수록 직접 연결이 많습니다';
    for (const chip of topicChips.children) chip.setAttribute('aria-pressed', String(chip.dataset.topic === topicId));

    refresh();
    arrange();
  }

  function arrange() {
    if (topicId === null) placeMap();
    drawPositions();
    fit();
  }

  function bindNode(node) {
    const { element } = node;
    element.addEventListener('pointerenter', (event) => {
      if (event.pointerType === 'touch') return;
      hovered = node;
      updateLabels();
    });
    element.addEventListener('pointerleave', () => {
      if (hovered === node) hovered = null;
      updateLabels();
    });
    element.addEventListener('focus', () => { focused = node; updateLabels(); });
    element.addEventListener('blur', () => { if (focused === node) focused = null; updateLabels(); });
    element.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      activate(node);
    });
  }

  function activate(node) {
    if (node.topic) go(node.topic.id, null);
    else go(topicId, node.post);
  }

  /** 검색·태그·선택에 따라 강조와 패널을 새로 맞춘다. 배치는 건드리지 않는다. */
  function refresh() {
    const query = normalize(searchInput.value);
    const tag = tagSelect.value;
    matches = query || tag
      ? posts.filter((post) => (!tag || post.tags.includes(tag)) && (!query || haystack(post).includes(query)))
      : null;
    const matched = new Set(matches);

    for (const node of nodes) {
      const { element } = node;
      if (node.topic) {
        const total = node.topic.posts.length;
        const count = matches ? node.topic.posts.filter((post) => matched.has(post)).length : total;
        node.countText.textContent = matches ? `${count} / ${total}편` : `${total}편`;
        element.setAttribute('aria-label', `${node.topic.label}, 글 ${total}편${matches ? ` 중 ${count}편 일치` : ''}. 펼치기`);
        node.dimmed = count === 0;
      } else {
        const isSelected = node.post === selected;
        node.neighbor = Boolean(selected?.neighbors.has(node.post));
        node.match = matched.has(node.post);
        node.dimmed = selected ? !isSelected && !node.neighbor : Boolean(matches) && !node.match;
        element.classList.toggle('is-selected', isSelected);
        element.classList.toggle('is-match', node.match);
        element.setAttribute('aria-pressed', String(isSelected));
      }
      element.classList.toggle('is-dimmed', node.dimmed);
    }
    for (const { source, target, element } of edges) {
      const active = Boolean(selected) && (source.post === selected || target.post === selected);
      element.classList.toggle('is-active', active);
      element.classList.toggle('is-dimmed', !active && (Boolean(selected) || source.dimmed || target.dimmed));
    }
    if (selected) renderDetail(selected);
    else if (matches) renderResults();
    else { detail.hidden = true; detail.replaceChildren(); }
    updateLabels();
  }

  function haystack(post) {
    post.haystack ??= normalize([post.title, post.seo, ...post.tags, ...post.categories].join(' '));
    return post.haystack;
  }

  /* ---------------------------------------------------------------- */
  /* 상세 패널                                                         */
  /* ---------------------------------------------------------------- */
  const closeButton = (label) => `<button type="button" class="graph-detail__close" aria-label="${label}"><i class="fas fa-xmark" aria-hidden="true"></i></button>`;
  const topicLabel = (post) => topicsById.get(post.topic).label;

  function postItem(post, note) {
    return `<li><button type="button" data-post="${escapeHtml(post.id)}">${escapeHtml(post.title)}</button><small>${escapeHtml(note)}</small></li>`;
  }

  function renderDetail(post) {
    const direct = [...post.neighbors]
      .map(([neighbor, reasons]) => ({ neighbor, reasons, outside: neighbor.topic !== post.topic }))
      .sort((a, b) => b.reasons.size - a.reasons.size || a.outside - b.outside || a.neighbor.title.localeCompare(b.neighbor.title))
      .map(({ neighbor, reasons, outside }) => postItem(neighbor, [...reasons, ...(outside ? [topicLabel(neighbor)] : [])].join(' · ')));
    const telling = post.tags.filter(isTelling);
    const similar = posts
      .filter((other) => other !== post && !post.neighbors.has(other))
      .map((other) => ({ other, shared: telling.filter((tag) => other.tags.includes(tag)) }))
      .filter(({ shared }) => shared.length)
      .map((entry) => ({ ...entry, weight: entry.shared.reduce((sum, tag) => sum + tagWeight(tag), 0) }))
      .sort((a, b) => b.weight - a.weight || a.other.title.localeCompare(b.other.title))
      .slice(0, SIMILAR_LIMIT)
      .map(({ other, shared }) => postItem(other, shared.map((tag) => `#${tag}`).join(' ')));

    detail.hidden = false;
    detail.scrollTop = 0;
    detail.innerHTML = `
      ${closeButton('상세 닫기')}
      <h2><a href="${escapeHtml(post.url)}">${escapeHtml(post.title)}</a></h2>
      <p class="graph-detail-meta">${escapeHtml(topicLabel(post))} · ${escapeHtml(post.date)}</p>
      <p class="graph-detail-excerpt">${escapeHtml(post.excerpt)}</p>
      <h3>직접 연결된 글 · ${direct.length}</h3>
      <ul class="graph-neighbor-list">${direct.slice(0, NEIGHBOR_LIMIT).join('') || '<li><small>직접 연결된 글이 없습니다.</small></li>'}</ul>
      ${direct.length > NEIGHBOR_LIMIT ? `<button type="button" class="graph-more">나머지 ${direct.length - NEIGHBOR_LIMIT}편 보기</button>` : ''}
      ${similar.length ? `<h3>비슷한 글</h3><ul class="graph-neighbor-list">${similar.join('')}</ul>` : ''}
      <h3>태그</h3>
      <div class="graph-tag-list">${post.tags.map((tag) => (tagFrequency.get(tag) > 1
        ? `<button type="button" class="graph-tag" data-tag="${escapeHtml(tag)}">#${escapeHtml(tag)}</button>`
        : `<span class="graph-tag is-single">#${escapeHtml(tag)}</span>`)).join('')}</div>`;
    detail.querySelector('.graph-more')?.addEventListener('click', (event) => {
      const list = event.currentTarget.previousElementSibling;
      list.insertAdjacentHTML('beforeend', direct.slice(NEIGHBOR_LIMIT).join(''));
      event.currentTarget.remove();
      list.children[NEIGHBOR_LIMIT].querySelector('button').focus();
    });
  }

  function renderResults() {
    const query = normalize(searchInput.value);
    const inTitle = (post) => Number(Boolean(query) && normalize(`${post.title} ${post.short}`).includes(query));
    const ordered = [...matches].sort((a, b) => inTitle(b) - inTitle(a) || b.neighbors.size - a.neighbors.size);
    detail.hidden = false;
    detail.scrollTop = 0;
    detail.innerHTML = `
      ${closeButton('검색 지우기')}
      <h2>검색 결과 ${matches.length}편</h2>
      ${matches.length ? '' : '<p class="graph-detail-excerpt">조건에 맞는 글이 없습니다. 검색어를 줄이거나 태그를 바꿔 보세요.</p>'}
      <ul class="graph-neighbor-list">${ordered.slice(0, RESULT_LIMIT).map((post) => postItem(post, topicLabel(post))).join('')}</ul>
      ${matches.length > RESULT_LIMIT ? `<p class="graph-detail-meta">연결이 많은 ${RESULT_LIMIT}편만 보여 줍니다.</p>` : ''}`;
  }

  detail.addEventListener('click', (event) => {
    const button = event.target.closest('button');
    if (!button) return;
    if (button.classList.contains('graph-detail__close')) {
      closePanel();
    } else if (button.dataset.post) {
      const post = postsById.get(button.dataset.post);
      go(post.topic, post);
      detail.querySelector('h2 a')?.focus({ preventScroll: true });
    } else if (button.dataset.tag) {
      tagSelect.value = button.dataset.tag;
      searchInput.value = '';
      go(null, null);
      tagSelect.focus({ preventScroll: true });
    }
  });

  function closePanel() {
    const post = selected;
    if (post) {
      go(topicId, null);
      nodes.find((node) => node.post === post)?.element.focus({ preventScroll: true });
      return;
    }
    searchInput.value = '';
    tagSelect.value = '';
    refresh();
    if (!viewMoved) arrange();
    writeParams();
    searchInput.focus({ preventScroll: true });
  }

  /* ---------------------------------------------------------------- */
  /* 이름표. 글자 크기를 화면 기준으로 고정해, 확대할수록 더 많이 보인다. */
  /* ---------------------------------------------------------------- */
  function labelPriority(node) {
    if (node === focused) return 6;
    if (node === hovered) return 5;
    if (node.post === selected) return 4;
    if (node.match && !node.dimmed) return 3;
    if (node.neighbor) return 2;
    return node.dimmed ? 0 : 1;
  }

  function updateLabels() {
    const { width, height } = canvasSize;
    if (topicId === null || !width) return;
    const { x, y, scale } = transform;
    const boxes = [];
    const discs = nodes.filter((node) => !node.dimmed).map((node) => ({ node, x: x + node.x * scale, y: y + node.y * scale, r: node.radius * scale }));
    const coversDisc = (box, own) => discs.some((disc) => disc.node !== own
      && Math.hypot(disc.x - Math.max(box.left + 4, Math.min(disc.x, box.right - 4)), disc.y - Math.max(box.top, Math.min(disc.y, box.bottom))) < disc.r);
    const shown = new Set();
    const ranked = nodes.map((node) => ({ node, priority: labelPriority(node) }))
      .filter(({ priority }) => priority)
      .sort((a, b) => b.priority - a.priority || b.node.inner - a.node.inner);
    for (const { node, priority } of ranked) {
      const cx = x + node.x * scale;
      const top = y + (node.y + node.radius) * scale;
      const box = { left: cx - node.labelWidth / 2 - 5, right: cx + node.labelWidth / 2 + 5, top: top - 1, bottom: top + LABEL_SIZE * 1.5 };
      if (priority < 4 && (box.left < 0 || box.top < 0 || box.right > width || box.bottom > height)) continue;
      if (priority < 4 && coversDisc(box, node)) continue;
      if (boxes.some((other) => box.left < other.right && box.right > other.left && box.top < other.bottom && box.bottom > other.top)) continue;
      boxes.push(box);
      shown.add(node);
    }
    for (const node of nodes) node.label.classList.toggle('has-label', shown.has(node));
  }

  /* ---------------------------------------------------------------- */
  /* 확대와 이동                                                       */
  /* ---------------------------------------------------------------- */
  function applyTransform() {
    viewport.setAttribute('transform', `translate(${transform.x} ${transform.y}) scale(${transform.scale})`);
    viewport.style.setProperty('--label-size', `${LABEL_SIZE / transform.scale}px`);
    // 지도가 작아지면 주제 이름을 원 안에 들어가는 만큼 키운다.
    for (const { topic, text, textLimit } of nodes) {
      if (topic) text.setAttribute('transform', `scale(${Math.max(1, Math.min(textLimit, 0.82 / transform.scale)).toFixed(3)})`);
    }
    updateLabels();
  }

  function panelWidth() {
    return !detail.hidden && getComputedStyle(detail).position === 'absolute' ? detail.offsetWidth + 24 : 0;
  }

  /** 확대 버튼, 위치 표시, 떠 있는 패널을 뺀 그림 영역. */
  function freeArea() {
    const rect = svg.getBoundingClientRect();
    const narrow = rect.width < 600;
    const pad = narrow ? 12 : 32;
    const left = narrow ? pad : zoomControls.getBoundingClientRect().right - rect.left + pad;
    const top = path.hidden ? pad : 56;
    return {
      left,
      top,
      width: Math.max(80, rect.width - left - pad - panelWidth()),
      height: Math.max(80, rect.height - top - pad - (path.hidden ? 0 : 14)),
    };
  }

  function boundsOf(items) {
    return {
      left: Math.min(...items.map((item) => item.x - item.radius)),
      right: Math.max(...items.map((item) => item.x + item.radius)),
      top: Math.min(...items.map((item) => item.y - item.radius)),
      bottom: Math.max(...items.map((item) => item.y + item.radius)),
    };
  }

  function fit() {
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height || !nodes.length) return;
    canvasSize = { width: rect.width, height: rect.height };
    // 글을 골랐으면 그 글과 이웃만, 아니면 전체를 화면에 맞춘다.
    const bounds = boundsOf(selected ? nodes.filter((node) => node.post === selected || node.neighbor) : nodes);
    const { left, top, width, height } = freeArea();
    const scale = Math.min(selected ? 1.5 : topicId ? 1.9 : 1.25, width / (bounds.right - bounds.left), height / (bounds.bottom - bounds.top));
    transform = {
      scale,
      x: left + width / 2 - ((bounds.left + bounds.right) / 2) * scale,
      y: top + height / 2 - ((bounds.top + bounds.bottom) / 2) * scale,
    };
    applyTransform();
  }

  /** 휴대폰에서는 패널이 그림 아래에 있으므로, 화면 밖이면 보이는 데까지 내린다. */
  function showPanel() {
    if (getComputedStyle(detail).position === 'absolute') return;
    const { top } = detail.getBoundingClientRect();
    if (top < window.innerHeight * 0.75) return;
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.scrollBy({ top: top - window.innerHeight * 0.55, behavior: calm ? 'instant' : 'smooth' });
  }

  /** 고른 글이 패널 뒤나 화면 밖에 있으면 보이는 자리로 옮긴다. */
  function reveal(node) {
    if (!node) return;
    const { width, height } = canvasSize;
    const limit = width - panelWidth() - 60;
    const sx = transform.x + node.x * transform.scale;
    const sy = transform.y + node.y * transform.scale;
    if (sx >= 70 && sx <= limit && sy >= 60 && sy <= height - 40) return;
    transform.x += Math.max(70, limit / 2) - sx;
    transform.y += height / 2 - sy;
    viewMoved = true;
    applyTransform();
  }

  function zoomAt(factor, clientX, clientY) {
    viewMoved = true;
    const rect = svg.getBoundingClientRect();
    const px = clientX == null ? rect.width / 2 : clientX - rect.left;
    const py = clientY == null ? rect.height / 2 : clientY - rect.top;
    const scale = Math.min(5, Math.max(0.25, transform.scale * factor));
    const ratio = scale / transform.scale;
    transform = { scale, x: px - (px - transform.x) * ratio, y: py - (py - transform.y) * ratio };
    applyTransform();
  }

  svg.addEventListener('wheel', (event) => {
    event.preventDefault();
    zoomAt(event.deltaY < 0 ? 1.12 : 0.89, event.clientX, event.clientY);
  }, { passive: false });

  svg.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || pan) return;
    const element = event.target.closest('.graph-node');
    pan = {
      id: event.pointerId, x: event.clientX, y: event.clientY, tx: transform.x, ty: transform.y, moved: false,
      node: element ? nodes.find((node) => node.element === element) : null,
    };
    svg.setPointerCapture(event.pointerId);
  });

  svg.addEventListener('pointermove', (event) => {
    if (!pan || event.pointerId !== pan.id) return;
    const dx = event.clientX - pan.x;
    const dy = event.clientY - pan.y;
    if (!pan.moved && Math.hypot(dx, dy) < 4) return;
    pan.moved = true;
    viewMoved = true;
    svg.classList.add('is-panning');
    transform.x = pan.tx + dx;
    transform.y = pan.ty + dy;
    applyTransform();
  });

  svg.addEventListener('pointerup', (event) => {
    if (!pan || event.pointerId !== pan.id) return;
    const { node, moved } = pan;
    endPan();
    if (moved) return;
    // 첫 번째 클릭으로 화면이 다시 맞춰질 수 있어, 두 번 누르기는 원이 아니라 누른 자리로 판단한다.
    const now = performance.now();
    if (now - lastClick.time < 400 && Math.hypot(event.clientX - lastClick.x, event.clientY - lastClick.y) < 8) {
      if (lastClick.node.post) window.location.href = lastClick.node.post.url;
      return;
    }
    if (!node) return;
    activate(node);
    lastClick = { node, time: now, x: event.clientX, y: event.clientY };
  });
  // 브라우저가 제스처를 가져가면(스크롤·핀치) pointerup 없이 끝난다.
  svg.addEventListener('pointercancel', endPan);

  function endPan() {
    pan = null;
    svg.classList.remove('is-panning');
  }

  /* ---------------------------------------------------------------- */
  /* 이동과 주소                                                       */
  /* ---------------------------------------------------------------- */
  function go(nextTopic, post) {
    const changed = nextTopic !== topicId;
    const previous = topicId;
    topicId = nextTopic;
    selected = post;
    writeParams(changed);
    if (!changed) {
      refresh();
      if (!viewMoved) fit();     // 패널이 열리고 닫힌 만큼 다시 맞춘다.
      else reveal(nodes.find((node) => node.post && node.post === selected));
      if (post) showPanel();
      return;
    }
    render();
    // 눌렀던 원이 사라지므로 키보드 위치를 다음 화면으로 넘긴다.
    if (nextTopic) $('graph-back').focus({ preventScroll: true });
    else nodes.find((node) => node.topic.id === previous)?.element.focus({ preventScroll: true });
  }

  function readParams() {
    const params = new URLSearchParams(window.location.search);
    const node = params.get('node');
    selected = node ? postsById.get(node) ?? postsByAlias.get(normalize(node)) ?? null : null;
    const topic = topicsById.get(params.get('topic'));
    topicId = selected?.topic ?? (topic?.posts.length ? topic.id : null);
    const tag = params.get('tag') ?? '';
    tagSelect.value = [...tagSelect.options].some((option) => option.value === tag) ? tag : '';
    searchInput.value = params.get('q') ?? '';
  }

  function writeParams(push = false) {
    const url = new URL(window.location.href);
    const state = { topic: topicId, node: selected?.slug, tag: tagSelect.value, q: searchInput.value.trim() };
    for (const [key, value] of Object.entries(state)) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    url.searchParams.delete('category');
    url.searchParams.delete('mode');
    if (url.href === window.location.href) return;
    window.history[push ? 'pushState' : 'replaceState'](window.history.state, '', url);
  }

  function renderTopicChips() {
    topicChips.replaceChildren(...topics.map((topic) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'graph-quick';
      button.dataset.topic = topic.id;
      const dot = document.createElement('i');
      dot.className = 'graph-quick__dot';
      dot.style.background = topic.color;
      dot.setAttribute('aria-hidden', 'true');
      const count = document.createElement('small');
      count.textContent = topic.posts.length;
      button.append(dot, topic.label, count);
      button.addEventListener('click', () => {
        go(topicId === topic.id ? null : topic.id, null);
        button.focus({ preventScroll: true });
      });
      return button;
    }));
  }

  function onFilter() {
    selected = null;
    refresh();
    if (!viewMoved) arrange();
    writeParams();
  }

  searchInput.addEventListener('input', onFilter);
  tagSelect.addEventListener('change', onFilter);
  $('graph-reset').addEventListener('click', () => {
    searchInput.value = '';
    tagSelect.value = '';
    if (topicId === null) {
      selected = null;
      viewMoved = false;
      refresh();
      arrange();
      writeParams();
    } else go(null, null);
  });
  $('graph-back').addEventListener('click', () => go(null, null));
  $('graph-zoom-in').addEventListener('click', () => zoomAt(1.25));
  $('graph-zoom-out').addEventListener('click', () => zoomAt(0.8));
  $('graph-fit').addEventListener('click', () => { viewMoved = false; arrange(); });

  // Esc는 상세 패널, 주제 지도 순으로 한 단계씩 돌아간다.
  root.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || event.isComposing) return;
    if (!detail.hidden) closePanel();
    else if (topicId) go(null, null);
  });

  window.addEventListener('popstate', () => { readParams(); render(); });
  let lastWidth = 0;
  new ResizeObserver(([entry]) => {
    const { width } = entry.contentRect;
    const turned = lastWidth && (lastWidth < 600) !== (width < 600);
    lastWidth = width;
    if (turned) render();        // 가로세로 비율이 크게 바뀌면 배치도 다시 한다.
    else if (!viewMoved) arrange();
    else {
      canvasSize = { width, height: entry.contentRect.height };
      updateLabels();
    }
  }).observe(svg);

  renderTopicChips();
  readParams();
  render();
})();
