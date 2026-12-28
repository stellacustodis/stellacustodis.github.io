# frozen_string_literal: true

# _data/sections.yml 의 분야마다 글 목록 페이지를 만든다.
# /<slug>/, /<slug>/page2/ ... 순서이며 한 페이지의 글 수는 홈과 같은 site.paginate 를 쓴다.
module SectionPages
  # jekyll-paginate 의 Pager 는 주소가 paginate_path 하나로 고정돼 있어 분야별 주소를 못 만든다.
  Pager = Struct.new(:to_liquid)

  class SectionPage < Jekyll::Page
    attr_reader :pager

    def initialize(site, section, posts, number, total_pages, total_posts)
      @site = site
      @base = site.source
      @dir = SectionPages.path(section, number)
      @name = "index.html"
      process(@name)

      @content = ""
      @data = {
        "layout" => "section",
        "title" => section["title"],
        "description" => section["description"],
        "section" => section["slug"],
        "icon" => section["icon"],
      }
      if number > 1
        @data["title"] = "#{section["title"]} (#{number}페이지)"
        @data["heading"] = section["title"]
        @data["sitemap"] = false
      end

      previous = number - 1 if number > 1
      following = number + 1 if number < total_pages
      @pager = Pager.new({
        "page" => number,
        "per_page" => site.config["paginate"],
        "posts" => posts,
        "total_posts" => total_posts,
        "total_pages" => total_pages,
        "previous_page" => previous,
        "previous_page_path" => previous && SectionPages.path(section, previous),
        "next_page" => following,
        "next_page_path" => following && SectionPages.path(section, following),
      })
    end
  end

  def self.path(section, number)
    number > 1 ? "/#{section["slug"]}/page#{number}/" : "/#{section["slug"]}/"
  end

  class Generator < Jekyll::Generator
    safe true

    def generate(site)
      (site.data["sections"] || []).each do |section|
        posts = (site.categories[section["category"]] || []).reject { |post| post.data["hidden"] }
        if posts.empty?
          raise Jekyll::Errors::FatalException,
                "_data/sections.yml: '#{section["category"]}' 카테고리의 글이 없다"
        end

        chunks = posts.sort.reverse.each_slice(site.config["paginate"]).to_a
        chunks.each_with_index do |chunk, i|
          site.pages << SectionPage.new(site, section, chunk, i + 1, chunks.size, posts.size)
        end
      end
    end
  end
end
