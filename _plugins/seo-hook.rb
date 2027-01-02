# frozen_string_literal: true

# 검색·공유용 데이터를 페이지에 채운다.
# 1) 글이 적은 태그 페이지: noindex + 사이트맵 제외. 페이지와 링크는 그대로 둔다.
# 2) assets/img/og/<slug>.png 가 있는 글: 공유 카드로 쓰도록 og_card 를 넣는다.
# 3) 태그·카테고리·목록(/page2/ …) 페이지: 사이트맵에서만 뺀다. 색인은 막지 않는다.
module SeoHook
  class Generator < Jekyll::Generator
    safe true
    priority :lowest # jekyll-archives 가 태그 페이지를 만든 뒤

    def generate(site)
      min = site.config.fetch("min_posts_for_tag_index", 3).to_i
      site.pages.each do |page|
        next unless page.is_a?(Jekyll::Archives::Archive) && page.type == "tag"
        next if page.posts.size >= min

        page.data["noindex"] = true
        page.data["sitemap"] = false
      end

      site.posts.docs.each do |post|
        slug = Jekyll::Utils.slugify(Jekyll::URL.unescape_path(File.basename(post.url)), :mode => "ascii")
        card = "/assets/img/og/#{slug}.png"
        post.data["og_card"] = card if File.file?(site.in_source_dir(card))
      end
    end
  end
end

# jekyll-paginate 도 priority :lowest 라 생성 순서가 보장되지 않는다. 모든 생성이 끝난 뒤 처리한다.
Jekyll::Hooks.register :site, :pre_render do |site|
  site.pages.each do |page|
    listing = page.is_a?(Jekyll::Archives::Archive) || page.url.match?(%r{\A/page\d+/})
    page.data["sitemap"] = false if listing
  end
end
