# frozen_string_literal: true

# _data/conferences.yml 을 검사하고 /conferences/ 페이지와 리뷰 글이 쓸 값을 계산한다.
# 채택률은 저장하지 않고 제출·채택 수에서 구한다. 잘못된 자료가 있으면 빌드를 멈춘다.
module ConferenceStats
  PAGE = "/conferences/"
  REQUIRED = %w[id name full_name field since cycle topics formats about reputation homepage].freeze

  def self.fail!(message)
    raise Jekyll::Errors::FatalException, "_data/conferences.yml: #{message}"
  end

  # "CVPR 2024" -> ["cvpr", 2024]. 워크숍, Findings, 저널은 학회 이름과 정확히 같지 않아 빠진다.
  def self.parse_venue(site, venue)
    match = venue.to_s.strip.match(/\A(.+?)\s+(\d{4})\z/)
    id = match && names(site)[match[1].downcase]
    id && [id, match[2].to_i]
  end

  def self.names(site)
    @names ||= {}
    @names[site.object_id] ||= (site.data.dig("conferences", "items") || []).each_with_object({}) do |item, map|
      [item["name"], *Array(item["aliases"])].each { |name| map[name.downcase] = item["id"] }
    end
  end

  def self.link(site, venue)
    id, = parse_venue(site, venue)
    id && "#{site.config["baseurl"]}#{PAGE}##{id}"
  end

  def self.check(items, fields, source_keys)
    ids = items.map { |item| item["id"] }
    fail!("학회 id가 겹친다: #{ids.select { |id| ids.count(id) > 1 }.uniq.join(", ")}") if ids.uniq.size != ids.size

    items.each do |item|
      label = item["id"] || item["name"]
      missing = REQUIRED.select { |key| item[key].to_s.strip.empty? }
      fail!("#{label}에 #{missing.join(", ")} 값이 없다") if missing.any?
      fail!("#{label}의 분야 #{item["field"]}가 목록에 없다") unless fields.include?(item["field"])
      Array(item["tmi"]).each do |tmi|
        fail!("#{label}의 TMI에 출처가 없다: #{tmi["text"]}") if Array(tmi["sources"]).empty?
      end
      check_years(label, Array(item["years"]), source_keys)
    end
  end

  def self.check_years(label, rows, source_keys)
    years = rows.map { |row| row["year"] }
    fail!("#{label}의 연도가 겹친다") if years.uniq.size != years.size

    rows.each do |row|
      submitted, accepted = row.values_at("submitted", "accepted")
      next if submitted.nil? && accepted.nil?

      where = "#{label} #{row["year"]}"
      fail!("#{where}의 채택 수가 없거나 0이다") unless accepted.is_a?(Integer) && accepted.positive?
      fail!("#{where}의 채택 수가 제출 수보다 많다") if submitted && accepted > submitted
      source = row["source"]
      known = source.is_a?(Hash) ? source["url"] : source_keys.include?(source)
      fail!("#{where}에 출처가 없다") unless known
    end
  end

  def self.reviews(site)
    found = Hash.new { |hash, id| hash[id] = Hash.new { |years, year| years[year] = [] } }
    site.posts.docs.each do |post|
      paper = post.data["paper"]
      next if post.data["hidden"] || !paper.is_a?(Hash)

      id, year = parse_venue(site, paper["venue"])
      found[id][year] << { "title" => post.data["title"], "url" => post.url } if id
    end
    found
  end

  def self.rate(row)
    return unless row["submitted"] && row["accepted"]

    (row["accepted"] * 100.0 / row["submitted"]).round(1)
  end

  def self.enrich(item, reviews)
    rows = Array(item["years"]).sort_by { |row| -row["year"] }
    peak = rows.map { |row| row["submitted"].to_i }.max.to_i
    rows = rows.map do |row|
      bars = {}
      if row["submitted"] && peak.positive?
        bars["submitted_height"] = (row["submitted"] * 100.0 / peak).round(2)
        bars["accepted_height"] = (row["accepted"] * 100.0 / peak).round(2)
      end
      row.merge("rate" => rate(row)).merge(bars)
    end
    groups = reviews.sort_by { |year, _| -year }.map do |year, posts|
      { "year" => year, "posts" => posts.sort_by { |post| post["title"].downcase } }
    end
    item.merge(
      "years" => rows,
      "chart" => rows.select { |row| row["submitted"] }.reverse,
      "latest" => rows.find { |row| row["rate"] },
      "reviews" => groups,
      "review_count" => groups.sum { |group| group["posts"].size }
    )
  end

  class Generator < Jekyll::Generator
    safe true

    def generate(site)
      data = site.data["conferences"]
      return unless data

      items = data["items"]
      ConferenceStats.check(items, data["fields"].map { |field| field["id"] }, data["sources"].keys)
      reviews = ConferenceStats.reviews(site)
      view = items.map { |item| ConferenceStats.enrich(item, reviews[item["id"]]) }
      site.data["conference_view"] = view
      site.data["conference_series"] = view.map do |item|
        {
          "id" => item["id"], "name" => item["name"],
          "points" => item["chart"].map { |row| row.slice("year", "submitted", "accepted", "rate") },
        }
      end
    end
  end
end
