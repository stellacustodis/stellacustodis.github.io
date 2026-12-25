---
layout: page
title: Graph
icon: fas fa-circle-nodes
order: 1
permalink: /graph/
---

<link rel="stylesheet" href="{{ '/assets/css/graph.css' | relative_url }}">

<div class="knowledge-graph" id="knowledge-graph">
  <header class="graph-intro">
    <p>
      글을 주제별로 묶은 지도입니다. 주제를 누르면 그 안의 글이 펼쳐지고,
      선은 본문 링크나 관련 글 지정으로 직접 이어진 글을 뜻합니다.
    </p>
    <div class="graph-stats" aria-label="그래프 통계">
      <span>글 <strong id="graph-post-count">{{ site.posts | size }}</strong></span>
      <span>직접 연결 <strong id="graph-edge-count">0</strong></span>
    </div>
  </header>

  <div class="graph-toolbar" aria-label="그래프 필터">
    <label class="graph-search">
      <i class="fas fa-search" aria-hidden="true"></i>
      <input id="graph-search" type="search" aria-label="글 검색" placeholder="제목이나 태그 검색" autocomplete="off">
    </label>

    <label class="graph-tag-filter">
      <select id="graph-tag" aria-label="태그 필터">
        <option value="">모든 태그</option>
      </select>
    </label>

    <button id="graph-reset" type="button" class="graph-button graph-reset" aria-label="처음 화면으로" title="처음 화면으로">
      <i class="fas fa-rotate-left" aria-hidden="true"></i>
    </button>
  </div>

  <section class="graph-stage" aria-label="게시글 관계 그래프">
    <div class="graph-canvas-wrap">
      <svg id="graph-canvas" role="group" aria-label="주제별 게시글 그래프">
        <g id="graph-viewport">
          <g id="graph-edges"></g>
          <g id="graph-nodes"></g>
          <g id="graph-labels"></g>
        </g>
      </svg>

      <div class="graph-zoom" aria-label="그래프 확대 및 축소">
        <button id="graph-zoom-in" type="button" aria-label="확대"><i class="fas fa-plus" aria-hidden="true"></i></button>
        <button id="graph-zoom-out" type="button" aria-label="축소"><i class="fas fa-minus" aria-hidden="true"></i></button>
        <button id="graph-fit" type="button" aria-label="화면에 맞추기"><i class="fas fa-expand" aria-hidden="true"></i></button>
      </div>

      <nav id="graph-path" class="graph-path" aria-label="그래프 위치" hidden>
        <button id="graph-back" type="button"><i class="fas fa-arrow-left" aria-hidden="true"></i> 전체 주제</button>
        <strong id="graph-path-title"></strong>
      </nav>

      <aside class="graph-detail" id="graph-detail" aria-live="polite" hidden></aside>
    </div>
    <p id="graph-help" class="graph-help"></p>
    <div id="graph-topics" class="graph-chips graph-topics" role="group" aria-label="주제 바로 가기"></div>
  </section>

  <noscript>
    <p class="prompt-warning">그래프를 보려면 브라우저에서 JavaScript를 활성화해야 합니다.</p>
  </noscript>
</div>

{%- assign graph_post_urls = site.posts | map: 'url' -%}
{%- assign graph_decoded_urls = '' | split: ',' -%}
{%- for graph_post_url in graph_post_urls -%}
  {%- assign graph_decoded_url = graph_post_url | replace: '+', '%2B' | url_decode -%}
  {%- assign graph_decoded_urls = graph_decoded_urls | push: graph_decoded_url -%}
{%- endfor -%}
{%- assign graph_base_prefix = '/posts/' | relative_url -%}
{%- assign graph_base_size = graph_base_prefix | size -%}
{%- capture graph_payload -%}
[
  {% for post in site.posts %}
    {%- assign graph_links = '' | split: ',' -%}
    {%- assign graph_anchors = post.content | split: '<a ' -%}
    {%- for graph_anchor in graph_anchors offset: 1 -%}
      {%- assign graph_attributes = graph_anchor | split: '>' | first | prepend: ' ' | split: ' href=' -%}
      {%- if graph_attributes.size > 1 -%}
        {%- assign graph_href = graph_attributes[1] -%}
        {%- assign graph_quote = graph_href | slice: 0, 1 -%}
        {%- if graph_quote == '"' or graph_quote == "'" -%}
          {%- assign graph_href = graph_href | remove_first: graph_quote | split: graph_quote | first | split: '#' | first | split: '?' | first -%}
          {%- assign graph_base_test = graph_href | slice: 0, graph_base_size -%}
          {%- if graph_base_prefix != '/posts/' and graph_base_test == graph_base_prefix -%}
            {%- assign graph_href = graph_href | remove_first: graph_base_prefix | prepend: '/posts/' -%}
          {%- endif -%}
          {%- assign graph_prefix = graph_href | slice: 0, 7 -%}
          {%- if graph_prefix == '/posts/' -%}
            {%- unless graph_post_urls contains graph_href -%}
              {%- assign graph_decoded_href = graph_href | replace: '+', '%2B' | url_decode -%}
              {%- assign graph_href = '' -%}
              {%- for graph_decoded_url in graph_decoded_urls -%}
                {%- if graph_decoded_url == graph_decoded_href -%}
                  {%- assign graph_href = graph_post_urls[forloop.index0] -%}
                  {%- break -%}
                {%- endif -%}
              {%- endfor -%}
            {%- endunless -%}
            {%- if graph_href != '' and graph_href != post.url -%}
              {%- assign graph_links = graph_links | push: graph_href -%}
            {%- endif -%}
          {%- endif -%}
        {%- endif -%}
      {%- endif -%}
    {%- endfor -%}
    {
      "id": {{ post.url | jsonify }},
      "title": {{ post.title | jsonify }},
      "seo": {{ post.seo_title | jsonify }},
      "url": {{ post.url | relative_url | jsonify }},
      "date": {{ post.date | date: "%Y-%m-%d" | jsonify }},
      "categories": {{ post.categories | default: empty | jsonify }},
      "tags": {{ post.tags | default: empty | jsonify }},
      "related": {{ post.related | default: empty | jsonify }},
      "links": {{ graph_links | uniq | jsonify }},
      "excerpt": {{ post.excerpt | strip_html | strip_newlines | truncate: 180 | jsonify }}
    }{% unless forloop.last %},{% endunless %}
  {% endfor %}
]
{%- endcapture -%}
<script id="graph-data" type="application/json">{{ graph_payload | replace: '<', '\u003c' }}</script>
{%- comment -%} 논문 글의 주제는 라이브러리 분류(task, family)의 첫 값으로 정한다. {%- endcomment -%}
<script id="graph-library" type="application/json">[
  {%- assign graph_first = true -%}
  {%- for paper in site.data.library.papers -%}
    {%- if paper.post and paper.post != '' -%}
      {%- unless graph_first -%},{%- endunless -%}
      {%- assign graph_first = false -%}
      [{{ paper.post | jsonify }},{{ paper.task[0] | jsonify }},{{ paper.family[0] | jsonify }}]
    {%- endif -%}
  {%- endfor -%}
]</script>
<script src="{{ '/assets/js/graph.js' | relative_url }}"></script>
