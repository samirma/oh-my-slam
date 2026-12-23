"""``server.sh``: the oh-my-slam HTTP service for the robot-guide skill (``specs/api.md``).

One long-lived Starlette process serves ``/api/``. It owns no model: mapping runs through the
mapping, reconstruction and segmentation APIs, which reach the inference server. Every JSON body
follows ``api.schema.json`` (a copy of ``specs/api.schema.json``; its version
``schema.SCHEMA_VERSION``, a minor of ``oms/2``).

Modules:

* ``schema`` — the JSON Schema and its validators;
* ``errors`` — the typed errors of api.md §8;
* ``routes`` — the endpoint definitions, from which ``app`` routes and ``openapi`` documents;
* ``app`` — the Starlette application;
* ``store`` — maps, cameras and versions on disk;
* ``jobs`` — update jobs and their worker;
* ``update`` — an update job: per-frame checks, then ``prior_first``;
* ``prior_first`` — registration, fusion, objects and commit of an update;
* ``cameras`` — the requests' cameras, rectified to the pinhole the mapper sees;
* ``backend`` — the mapper and depth model behind an update;
* ``inference`` — the inference server's state, started and stopped with the service;
* ``main`` — the command line.
"""
