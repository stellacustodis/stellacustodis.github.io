---
layout: page
title: AI 학회
description: "NeurIPS, ICML, ICLR, CVPR, ACL 등 AI 학회의 소개, 연도별 제출·채택 통계, 명성과 뒷이야기를 정리한 페이지."
icon: fas fa-landmark
order: 2.5
permalink: /conferences/
---

{% assign conf = site.data.conferences %}
{% assign items = site.data.conference_view %}

<link rel="stylesheet" href="{{ '/assets/css/conferences.css' | relative_url }}">

<div class="conf" id="conferences">
<p class="conf-intro">논문 옆에 붙은 학회 이름이 어떤 곳인지 정리했습니다. AI 학회 {{ items | size }}곳의 소개와 2013년 이후 통계, 학계에서의 평가, 알아 두면 재미있는 뒷이야기를 담았습니다. 이름을 누르면 자세한 내용이 열립니다.</p>

<div class="conf-chips" id="conf-filter" role="group" aria-label="분야 필터" hidden>
<button type="button" data-field="" aria-pressed="true">전체 <small>{{ items | size }}</small></button>
{% for field in conf.fields %}{% assign in_field = items | where: "field", field.id %}<button type="button" data-field="{{ field.id }}" aria-pressed="false">{{ field.label }} <small>{{ in_field | size }}</small></button>
{% endfor %}</div>

<h2 id="overview">한눈에 보기</h2>

<div class="conf-table-wrap">
<table class="conf-table" id="conf-overview">
<thead><tr>
<th scope="col" data-key="name">학회</th>
<th scope="col" data-key="since" class="num">시작</th>
<th scope="col" data-key="submitted" class="num">최근 제출</th>
<th scope="col" data-key="accepted" class="num">채택</th>
<th scope="col" data-key="rate" class="num">채택률</th>
<th scope="col" data-key="h5" class="num">h5-index</th>
<th scope="col" data-key="reviews" class="num">블로그 리뷰</th>
</tr></thead>
<tbody>
{% for item in items %}{% assign field = conf.fields | where: "id", item.field | first %}<tr data-field="{{ item.field }}" data-name="{{ item.name }}" data-since="{{ item.since }}" data-submitted="{{ item.latest.submitted }}" data-accepted="{{ item.latest.accepted }}" data-rate="{{ item.latest.rate }}" data-h5="{{ item.h5 }}" data-reviews="{{ item.review_count }}">
<th scope="row"><a href="#{{ item.id }}">{{ item.name }}</a><small>{{ field.label }}</small></th>
<td class="num">{{ item.since }}</td>
{% if item.latest %}<td class="num">{% include conf-number.html value=item.latest.submitted %}<small>{{ item.latest.year }}</small></td>
<td class="num">{% include conf-number.html value=item.latest.accepted %}</td>
<td class="num">{{ item.latest.rate }}%</td>{% else %}<td class="num">–</td><td class="num">–</td><td class="num">–</td>{% endif %}
<td class="num">{{ item.h5 | default: "–" }}</td>
<td class="num">{{ item.review_count }}</td>
</tr>
{% endfor %}</tbody>
</table>
</div>

<section id="conf-compare" hidden>
<h2 id="compare">학회 비교</h2>
<p class="conf-note">최대 6곳까지 고를 수 있습니다. 그래프 위에 마우스를 올리거나 방향키를 누르면 그해의 값이 나옵니다.</p>
<div class="conf-picker" id="conf-picker" role="group" aria-label="비교할 학회"></div>
<p class="conf-note" id="conf-picker-status" role="status"></p>
<div class="conf-legend" id="conf-legend"></div>
<div class="conf-charts">
<figure><figcaption>제출 논문 수</figcaption><div class="conf-chart" data-metric="submitted"></div></figure>
<figure><figcaption>채택률 (%)</figcaption><div class="conf-chart" data-metric="rate"></div></figure>
</div>
</section>

<h2 id="details">학회별 자세히 보기</h2>

{% for field in conf.fields %}{% assign in_field = items | where: "field", field.id %}
<section class="conf-group" data-field="{{ field.id }}">
<h3>{{ field.label }}</h3>
{% for item in in_field %}{% include conf-card.html item=item sources=conf.sources h5_basis=conf.h5_basis %}
{% endfor %}</section>
{% endfor %}

<h2 id="sources">숫자를 읽는 법과 출처</h2>

{% for note in conf.notes %}<p>{{ note }}</p>
{% endfor %}
<ul class="conf-sources">
{% for entry in conf.sources %}{% assign source = entry[1] %}<li><a href="{{ source.url }}" target="_blank" rel="noopener">{{ source.label }}</a>{% if source.note %}: {{ source.note }}{% endif %}</li>
{% endfor %}</ul>
<p class="conf-note">마지막 확인: {{ conf.checked }}</p>
</div>

<script type="application/json" id="conf-data">{{ site.data.conference_series | jsonify }}</script>
<script defer src="{{ '/assets/js/conferences.js' | relative_url }}"></script>
