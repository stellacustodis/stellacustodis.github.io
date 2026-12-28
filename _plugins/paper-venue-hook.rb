# frozen_string_literal: true

require "cgi"

# 논문 리뷰의 발표 학회·연도·발표 형식, 저자 소속 기관, 저명한 저자를 제목 아래에 보여준다.
# 학회 소개 페이지에 있는 학회면 이름에 그 카드로 가는 링크를 건다(conference-stats.rb).
# 값은 front matter의 paper.venue, paper.presentation, paper.institutions, paper.notable_authors에서 온다.
module PaperVenue
  MAX_INSTITUTIONS = 6

  def self.list(value)
    Array(value).map { |item| item.to_s.strip }.reject(&:empty?)
  end

  def self.row(label, names, max = names.size)
    return "" if names.empty?

    text = names.join(", ")
    text = "#{names.first(max - 1).join(", ")} 외 #{names.size - max + 1}곳" if names.size > max
    %(<div class="paper-people-row"><dt>#{label}</dt><dd>#{CGI.escapeHTML(text)}</dd></div>)
  end

  def self.html(paper, venue_url = nil)
    venue = paper["venue"].to_s.strip
    kind = paper["presentation"].to_s.strip
    out = +""
    unless venue.empty?
      badge = kind.empty? ? "" : %(<span class="paper-venue-kind">#{CGI.escapeHTML(kind)}</span>)
      name = CGI.escapeHTML(venue)
      name = %(<a href="#{CGI.escapeHTML(venue_url)}" title="학회 소개와 연도별 통계 보기">#{name}</a>) if venue_url
      out << %(<p class="paper-venue"><span class="paper-venue-name">#{name}</span>#{badge}</p>)
    end

    rows = row("소속", list(paper["institutions"]), MAX_INSTITUTIONS) + row("저명 저자", list(paper["notable_authors"]))
    out << %(<dl class="paper-people">#{rows}</dl>) unless rows.empty?
    out
  end
end

Jekyll::Hooks.register :posts, :post_render do |post|
  paper = post.data["paper"]
  next unless paper.is_a?(Hash)

  line = PaperVenue.html(paper, ConferenceStats.link(post.site, paper["venue"]))
  next if line.empty?

  # 테마 post.html의 글 제목 바로 뒤. 본문에는 이 속성을 가진 h1이 없다.
  post.output = post.output.sub(%r{<h1 data-toc-skip(?:="")?>.*?</h1>}m) { |title| title + line }
end
