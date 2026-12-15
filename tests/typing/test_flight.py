from __future__ import annotations

import asyncio

from typing import TYPE_CHECKING, Iterable, Iterator

import pyarrow as pa

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow._flight as native
    import pyarrow.flight as fl
    import pyarrow.ipc as ipc


def test_action_messages():
    kind = fl.ActionType("refresh", "Refresh the cache")
    assert_type(kind.type, str)
    assert_type(kind.description, str)
    action = kind.make_action(pa.py_buffer(b"key"))
    assert_type(action, fl.Action)
    assert_type(action.type, str)
    assert_type(action.body, pa.Buffer)
    assert_type(action.serialize(), bytes)
    assert_type(fl.Action.deserialize(action.serialize()), fl.Action)
    result = fl.Result(fl.Action(b"refresh", b"key").body)
    assert_type(result.body, pa.Buffer)
    assert_type(result.serialize(), bytes)
    assert_type(fl.Result.deserialize(result.serialize()), fl.Result)
    kind.make_action("text")  # E: invalid-argument-type
    fl.Action.deserialize(result.body)  # E: invalid-argument-type


def test_descriptors_and_endpoints():
    descriptor = fl.FlightDescriptor.for_path("datasets", b"events")
    assert_type(descriptor, fl.FlightDescriptor)
    assert_type(descriptor.descriptor_type, fl.DescriptorType)
    if descriptor.descriptor_type == fl.DescriptorType.PATH:
        assert_type(descriptor.path, list[bytes] | None)
    command = fl.FlightDescriptor.for_command(b"select 1")
    assert_type(command.command, bytes | None)
    assert_type(command.serialize(), bytes)
    assert_type(fl.FlightDescriptor.deserialize(command.serialize()), fl.FlightDescriptor)
    ticket = fl.Ticket("events")
    assert_type(ticket.ticket, bytes)
    assert_type(ticket.serialize(), bytes)
    assert_type(fl.Ticket.deserialize(ticket.serialize()), fl.Ticket)
    tcp = fl.Location.for_grpc_tcp("localhost", 3000)
    assert_type(tcp, fl.Location)
    assert_type(tcp.uri, bytes)
    assert_type(fl.Location(tcp.uri).equals(tcp), bool)
    tls = fl.Location.for_grpc_tls(b"localhost", 3001)
    assert_type(tls, fl.Location)
    assert_type(fl.Location.for_grpc_unix("/tmp/flight.sock"), fl.Location)
    endpoint = fl.FlightEndpoint(ticket, [tcp, tls, "grpc://localhost:3002"], app_metadata="tag")
    assert_type(endpoint.ticket, fl.Ticket)
    assert_type(endpoint.locations, list[fl.Location])
    assert_type(endpoint.expiration_time, pa.TimestampScalar | None)
    assert_type(endpoint.app_metadata, bytes)
    assert_type(endpoint.serialize(), bytes)
    assert_type(fl.FlightEndpoint.deserialize(endpoint.serialize()), fl.FlightEndpoint)
    fl.FlightEndpoint(ticket, [tcp], expiration_time=60)  # E: invalid-argument-type
    fl.FlightDescriptor.for_path(["events"])  # E: invalid-argument-type
    fl.Location.for_grpc_tls("localhost", "3001")  # E: invalid-argument-type


def test_flight_info():
    schema = pa.schema([("value", pa.int32())])
    result = fl.SchemaResult(schema)
    assert_type(result.schema, pa.Schema)
    assert_type(result.serialize(), bytes)
    assert_type(fl.SchemaResult.deserialize(result.serialize()), fl.SchemaResult)
    descriptor = fl.FlightDescriptor.for_path("values")
    info = fl.FlightInfo(
        schema,
        descriptor,
        [fl.FlightEndpoint(b"values", [])],
        total_records=12,
        total_bytes=None,
        ordered=True,
        app_metadata=b"version",
    )
    assert_type(info.schema, pa.Schema | None)
    assert_type(info.descriptor, fl.FlightDescriptor)
    assert_type(info.endpoints, list[fl.FlightEndpoint])
    assert_type(info.total_records, int)
    assert_type(info.total_bytes, int)
    assert_type(info.ordered, bool)
    assert_type(info.app_metadata, bytes)
    assert_type(info.serialize(), bytes)
    assert_type(fl.FlightInfo.deserialize(info.serialize()), fl.FlightInfo)
    fl.FlightInfo(schema, descriptor, [fl.Ticket("values")])  # E: invalid-argument-type


def test_client_discovery():
    client = fl.connect(
        ("localhost", 3000),
        tls_root_certs=b"ca",
        cert_chain=b"client",
        private_key=b"key",
        middleware=[fl.ClientMiddlewareFactory()],
        generic_options=[("grpc.keepalive_time_ms", 20)],
    )
    assert_type(client, fl.FlightClient)
    assert_type(client.wait_for_available(timeout=10), None)
    token = client.authenticate_basic_token("user", b"password")
    assert_type(token, tuple[bytes, bytes])
    options = fl.FlightCallOptions(
        timeout=1.5,
        headers=[token],
        read_options=ipc.IpcReadOptions(),
        write_options=ipc.IpcWriteOptions(),
    )
    assert_type(options.timeout, float | None)
    assert_type(options.headers, list[tuple[bytes, bytes]])
    assert_type(options.read_options, ipc.IpcReadOptions)
    assert_type(options.write_options, ipc.IpcWriteOptions)
    assert_type(client.list_actions(options), list[fl.ActionType])
    assert_type(client.do_action("refresh"), Iterator[fl.Result])
    assert_type(next(client.do_action(("check", b"key"))), fl.Result)
    assert_type(next(client.do_action(fl.Action("check", b"key"), options)), fl.Result)
    info = next(client.list_flights(b"events", options=options))
    assert_type(info, fl.FlightInfo)
    assert_type(client.get_flight_info(info.descriptor, options), fl.FlightInfo)
    assert_type(client.get_schema(info.descriptor, options), fl.SchemaResult)
    assert_type(client.close(), None)
    legacy = fl.FlightClient.connect(("localhost", 3000))  # E: deprecated
    assert_type(legacy, fl.FlightClient)
    fl.connect(("localhost", "3000"))  # E: invalid-argument-type
    fl.FlightCallOptions(headers=[("key", "value")])  # E: invalid-argument-type
    client.do_action(("check", 1))  # E: invalid-argument-type
    client.get_schema(fl.Ticket("events"))  # E: invalid-argument-type


def test_async_client():
    client = fl.FlightClient(fl.Location("grpc://localhost:3000"))
    assert_type(client.supports_async, bool)
    assert_type(client.as_async(), native.AsyncioFlightClient)
    descriptor = fl.FlightDescriptor.for_path("events")

    async def fetch():
        rpc = native.AsyncioFlightClient(client)
        info = await rpc.get_flight_info(descriptor, options=fl.FlightCallOptions())
        assert_type(info, fl.FlightInfo)
        call = native.AsyncioCall[fl.FlightInfo]()
        assert_type(call.as_awaitable(), asyncio.Future[fl.FlightInfo])
        assert_type(call.wakeup(info), None)
        call.wakeup(fl.FlightTimedOutError())
        call.wakeup(descriptor)  # E: invalid-argument-type
        await rpc.get_flight_info(descriptor, None)  # E: too-many-positional-arguments


def test_client_streams():
    with fl.FlightClient("grpc://localhost:3000", write_size_limit_bytes=4096) as client:
        assert_type(client, fl.FlightClient)
        batch = pa.record_batch({"value": [1]})
        desc = fl.FlightDescriptor.for_path("values")
        writer, receipts = client.do_put(desc, batch.schema)
        assert_type(writer, fl.FlightStreamWriter)
        assert_type(receipts, fl.FlightMetadataReader)
        assert_type(writer.write_batch(batch), None)
        assert_type(writer.write_table(pa.Table.from_batches([batch]), max_chunksize=1), None)
        assert_type(writer.write_with_metadata(batch, b"id"), None)
        assert_type(writer.done_writing(), None)
        assert_type(receipts.read(), pa.Buffer | None)
        assert_type(writer.close(), None)
        output, replies = client.do_exchange(desc, fl.FlightCallOptions())
        assert_type(output, fl.FlightStreamWriter)
        assert_type(replies, fl.FlightStreamReader)
        assert_type(output.begin(batch.schema, ipc.IpcWriteOptions()), None)
        assert_type(output.write_metadata(pa.py_buffer(b"header")), None)
        assert_type(replies.read_all(), pa.Table)
        reader = client.do_get(fl.Ticket(b"values"))
        assert_type(reader, fl.FlightStreamReader)
        assert_type(reader.schema, pa.Schema)
        assert_type(reader.stats, ipc.ReadStats)
        assert_type(next(reader), fl.FlightStreamChunk)
        chunk = reader.read_chunk()
        assert_type(chunk, fl.FlightStreamChunk)
        assert_type(chunk.data, pa.RecordBatch | None)
        assert_type(chunk.app_metadata, pa.Buffer | None)
        assert_type(next(iter(chunk)), pa.RecordBatch | pa.Buffer | None)
        assert_type(reader.to_reader(), pa.RecordBatchReader)
        assert_type(reader.cancel(), None)
        receipts.read_chunk()  # E: missing-attribute
        output.write_with_metadata(batch, "id")  # E: invalid-argument-type
        client.do_get(desc)  # E: invalid-argument-type


def test_data_streams():
    table = pa.table({"n": [1, 2]})
    batches = table.to_reader()
    stream = fl.RecordBatchStream(table, options=ipc.IpcWriteOptions())
    parts: list[fl.FlightDataStream] = [stream, fl.RecordBatchStream(batches)]
    batch = table.to_batches()[0]
    parts.append(fl.GeneratorStream(table.schema, [batch, table, batches, stream, (batch, b"n")]))
    fl.RecordBatchStream(batch)  # E: invalid-argument-type
    fl.GeneratorStream(table.schema, [(table, b"n")])  # E: invalid-argument-type


def test_server_callbacks():
    pair = fl.CertKeyPair("cert", "key")
    assert_type(pair.cert, str)
    assert_type(pair.key, str)
    with fl.FlightServerBase(
        ("localhost", 0),
        auth_handler=fl.ServerAuthHandler(),
        tls_certificates=[pair],
        verify_client=True,
        root_certificates=b"root",
        middleware={"trace": fl.TracingServerMiddlewareFactory()},
    ) as server:
        assert_type(server, fl.FlightServerBase)
        assert_type(server.port, int)
        assert_type(server.serve(), None)
        assert_type(server.run(), None)
        assert_type(server.shutdown(), None)
        assert_type(server.wait(), None)

    def dispatch(
        context: fl.ServerCallContext,
        reader: fl.MetadataRecordBatchReader,
        writer: fl.MetadataRecordBatchWriter,
        receipt: fl.FlightMetadataWriter,
    ):
        assert_type(context.peer(), str)
        assert_type(context.peer_identity(), bytes)
        assert_type(context.is_cancelled(), bool)
        assert_type(context.add_header("source", "cache"), None)
        assert_type(context.add_trailer("complete", "yes"), None)
        assert_type(context.get_middleware("trace"), fl.ServerMiddleware | None)
        desc = fl.FlightDescriptor.for_path("events")
        assert_type(server.list_flights(context, b""), Iterable[fl.FlightInfo])
        assert_type(server.get_flight_info(context, desc), fl.FlightInfo)
        assert_type(server.get_schema(context, desc), fl.SchemaResult)
        assert_type(server.do_get(context, fl.Ticket("events")), fl.FlightDataStream)
        assert_type(server.do_put(context, desc, reader, receipt), None)
        assert_type(server.do_exchange(context, desc, reader, writer), None)
        assert_type(receipt.write(b"saved"), None)
        assert_type(reader.read_all(), pa.Table)
        assert_type(server.list_actions(context), Iterable[fl.ActionType | tuple[str, str]])
        responses = server.do_action(context, fl.Action("status", b""))
        assert_type(responses, Iterable[fl.Result | pa.Buffer | bytes] | None)
        server.do_put(context, desc, reader, writer)  # E: invalid-argument-type
        server.do_get(context, desc)  # E: invalid-argument-type


def test_authentication():
    auth = fl.BasicAuth("user", b"secret")
    assert_type(auth.username, bytes)
    assert_type(auth.password, bytes)
    assert_type(auth.serialize(), bytes)
    assert_type(fl.BasicAuth.deserialize(auth.serialize()), fl.BasicAuth)
    handler = fl.ClientAuthHandler()
    client = fl.connect("grpc://localhost:3000")
    assert_type(client.authenticate(handler), None)
    assert_type(handler.get_token(), bytes | str)
    server = fl.ServerAuthHandler()
    assert_type(server.is_valid(b"token"), bytes | str)
    server.is_valid(True)  # E: invalid-argument-type
    client.authenticate(server)  # E: invalid-argument-type

    def handshake(
        sender: native.ClientAuthSender,
        incoming: native.ClientAuthReader,
        reply: native.ServerAuthSender,
        requests: native.ServerAuthReader,
    ):
        assert_type(handler.authenticate(sender, incoming), None)
        assert_type(server.authenticate(reply, requests), None)
        assert_type(sender.write(auth.serialize()), None)
        assert_type(requests.read(), bytes)
        assert_type(reply.write(b"token"), None)
        assert_type(incoming.read(), bytes)
        server.authenticate(sender, requests)  # E: invalid-argument-type


def test_middleware():
    info = fl.CallInfo(method=fl.FlightMethod.DO_GET)
    assert_type(info.method, fl.FlightMethod)
    client = fl.ClientMiddlewareFactory().start_call(info)
    assert_type(client, fl.ClientMiddleware | None)
    if client is not None:
        assert_type(
            client.sending_headers(), dict[str, str | bytes | list[str] | list[bytes]] | None
        )
        assert_type(client.received_headers({"data-bin": [b"value"]}), None)
        assert_type(client.call_completed(None), None)
        client.received_headers({"name": "value"})  # E: invalid-argument-type
    server = fl.ServerMiddlewareFactory().start_call(info, {"name": ["value"]})
    assert_type(server, fl.ServerMiddleware | None)
    if server is not None:
        assert_type(
            server.sending_headers(), dict[str, str | bytes | list[str] | list[bytes]] | None
        )
        assert_type(server.call_completed(fl.FlightServerError()), None)
    trace = native.TracingServerMiddleware({b"traceparent": b"id"})
    assert_type(trace.trace_context, dict[bytes, bytes])
    fl.CallInfo(fl.DescriptorType.CMD)  # E: invalid-argument-type


def test_rpc_errors():
    errors: list[fl.FlightError] = [
        fl.FlightCancelledError(),
        fl.FlightInternalError(),
        fl.FlightServerError(),
        fl.FlightTimedOutError(),
        fl.FlightUnauthenticatedError(),
        fl.FlightUnauthorizedError(),
        fl.FlightUnavailableError("offline", extra_info=b"details"),
    ]
    for error in errors:
        assert_type(error.extra_info, bytes)
    size = fl.FlightWriteSizeExceededError("too large", limit=100, actual=200)
    assert_type(size.limit, int)
    assert_type(size.actual, int)
    fl.FlightError(extra_info="details")  # E: invalid-argument-type
