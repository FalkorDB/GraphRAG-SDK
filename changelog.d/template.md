{#- towncrier template: renders the Keep a Changelog subsections of one release. Fragment text is used verbatim. -#}
{% for section, _ in sections.items() %}
{% for category, val in definitions.items() if category in sections[section] %}

### {{ definitions[category]['name'] }}

{% for text, values in sections[section][category].items() %}
- {{ text }}
{% endfor %}
{% endfor %}
{% endfor %}


