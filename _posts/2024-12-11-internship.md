---
layout: post
title: "What I Built at Imaginix: A Student Assistant for SJSU"
date: 2024-08-15 12:00:00
description: Notes from a summer spent building a self-hosted AI assistant for San José State students.
categories: AI
giscus_comments: true
tabs: false
related_posts: false
toc:
  sidebar: left
---

## The experience

This past summer I worked remotely as a developer at Imaginix, a small team building a student-information assistant for San José State. The idea is simple: students ask questions about campus stuff, and the assistant answers them. A lot of the people using it are first-gen students figuring out university bureaucracy for the first time, so it needs to give clear answers without making anyone pay for yet another AI subscription.

That last part shaped a lot of our decisions. The assistant runs on self-hosted LLaMA models instead of a commercial API. A university can't really eat per-query costs at scale, and a tool that gets more expensive with every question tends to quietly get shut off at some point. Hosting our own models meant we didn't have to worry about that.

## What I worked on

I did two main things.

**A vision-language module.** Students don't always send neat text questions. They send screenshots, campus maps, flyers, and photos of scanned documents. So we added a vision-language module that can read those directly, which beats asking someone to retype a financial-aid notice just to ask what it means.

**Pulling faculty and department info.** A lot of useful stuff lives on messy public websites like department pages, faculty directories, and program descriptions. I helped build a GPT-4 pipeline that extracts faculty and department info from those pages and feeds it into the assistant's knowledge base. That cut down on manual curation and kept answers reasonably current without needing a big ops team.

The assistant is now at **5K+ daily visits in production**, which is honestly my favorite part. It's not a benchmark number or a demo metric. It's just a lot of people actually using the thing.

## What stuck with me

To be clear, this was a team effort and I was one contributor among several. But a few things stood out:

- **Deployment is part of the design.** A model that works in a notebook is very different from a service that runs every day for thousands of people. Cost, latency, and maintenance end up deciding whether anything you built matters.
- **Supporting screenshots and scans wasn't a bonus feature.** It turned out to be one of the most useful things we added, because that's how students actually ask questions.
- **A lot of the work is unglamorous.** Scraping faculty pages and keeping a production assistant alive won't turn into a research paper. But it's what makes the tool useful, and I learned a ton doing it.

I left Imaginix with a better sense of what it takes to ship an AI system that holds up outside a demo: it has to be affordable to run, easy to use, and stable enough to keep working for the people relying on it.