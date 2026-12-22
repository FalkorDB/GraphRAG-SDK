{#- towncrier template: renders the Keep a Changelog subsections of one release.
    Fragment text is used verbatim, except that continuation lines are indented
    by two spaces under the bullet unless the fragment already indents them all. -#}
{% for section, _ in sections.items() %}
{% for category, val in definitions.items() if category in sections[section] %}

### {{ definitions[category]['name'] }}

{% for text, values in sections[section][category].items() %}
{% set ns = namespace(indented=true) %}
{% for line in text.split('\n')[1:] if line.strip() and not line.startswith('  ') %}
{% set ns.indented = false %}
{% endfor %}
- {{ text if ns.indented else text | indent(2) }}
{% endfor %}
{% endfor %}
{% endfor %}


