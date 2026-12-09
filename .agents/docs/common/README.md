<!-- source: ribuka/ddviz/.agents/docs/common/README.md @ f64daa26fd5b1a4fe30c2b3e13d3727139253d44 -->

# Common agent docs

Rules for the agent docs in this folder: what they may hold, and how other repositories copy them.

- This folder holds nothing specific to one repository. Copy it to other repositories as-is, as a whole folder.
- NEVER write here what belongs to one repository: its name, paths inside it (`tests/...`, `src/<package>/...`), Issue or PR numbers, or values measured and chosen in it (such as a pytest worker count).
- Put a repository's own rules in files outside this folder, and link from them to the files here. Files here link only to each other.
- In a copy, start each file with the line `<!-- source: <origin-repository>/.agents/docs/common/<file> @ <commit> -->`. The original files carry no such line.
- To update a copy, take the diff against the original and commit it in the copy's repository as a normal commit. NEVER share these files through symbolic links.
