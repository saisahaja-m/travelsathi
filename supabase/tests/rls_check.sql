-- Row-level-security self-test. Run in the Supabase SQL editor (or via any SQL client).
-- It impersonates two users and an anonymous visitor inside ONE transaction and always ends with an
-- exception whose message is the result, so everything is rolled back and no data is kept.
-- Expected message (verified 2026-12-20 on the travelsathi project):
--   A_msgs=2 ... spoof_conv_blocked bad_role_blocked msg_update_rows=0 spoof_profile_blocked
--   | B_sees_convs=0 B_sees_msgs=0 B_update_rows=0 B_delete_rows=0 intrude_blocked
--   | anon_convs=0 | A_title=A conv A_delete_cascade_msgs_left=0
-- (trigger_bumped reads false only because now() is frozen inside a single transaction;
--  the trigger itself was verified separately by backdating updated_at.)
do $$
declare
  a uuid := gen_random_uuid(); b uuid := gen_random_uuid(); c uuid; n int; res text := '';
begin
  insert into auth.users (id, aud, role, email) values
    (a, 'authenticated', 'authenticated', 'rls-a@test.invalid'),
    (b, 'authenticated', 'authenticated', 'rls-b@test.invalid');

  perform set_config('request.jwt.claims', json_build_object('sub', a, 'role', 'authenticated')::text, true);
  set local role authenticated;
  insert into public.conversations (user_id, title) values (a, 'A conv') returning id into c;
  insert into public.messages (conversation_id, user_id, role, content) values (c, a, 'user', 'hi');
  insert into public.messages (conversation_id, user_id, role, content) values (c, a, 'assistant', 'hello');
  res := res || 'A_msgs=' || (select count(*) from public.messages);
  begin insert into public.conversations (user_id, title) values (b, 'spoof');
        res := res || ' SPOOF_CONV_ALLOWED'; exception when others then res := res || ' spoof_conv_blocked'; end;
  begin insert into public.messages (conversation_id, user_id, role, content) values (c, a, 'system', 'x');
        res := res || ' BAD_ROLE_ALLOWED'; exception when others then res := res || ' bad_role_blocked'; end;
  update public.messages set content = 'edited' where conversation_id = c;
  get diagnostics n = row_count; res := res || ' msg_update_rows=' || n;
  begin insert into public.profiles (id, display_name) values (b, 'spoof');
        res := res || ' SPOOF_PROFILE_ALLOWED'; exception when others then res := res || ' spoof_profile_blocked'; end;

  perform set_config('request.jwt.claims', json_build_object('sub', b, 'role', 'authenticated')::text, true);
  res := res || ' | B_sees_convs=' || (select count(*) from public.conversations)
             || ' B_sees_msgs=' || (select count(*) from public.messages);
  update public.conversations set title = 'hacked' where id = c;
  get diagnostics n = row_count; res := res || ' B_update_rows=' || n;
  delete from public.conversations where id = c;
  get diagnostics n = row_count; res := res || ' B_delete_rows=' || n;
  begin insert into public.messages (conversation_id, user_id, role, content) values (c, b, 'user', 'intrude');
        res := res || ' INTRUDE_INTO_A_CONV_ALLOWED'; exception when others then res := res || ' intrude_blocked'; end;

  reset role; set local role anon;
  perform set_config('request.jwt.claims', '{"role":"anon"}', true);
  begin res := res || ' | anon_convs=' || (select count(*) from public.conversations);
  exception when others then res := res || ' | anon_denied'; end;

  reset role; set local role authenticated;
  perform set_config('request.jwt.claims', json_build_object('sub', a, 'role', 'authenticated')::text, true);
  res := res || ' | A_title=' || (select title from public.conversations where id = c);
  delete from public.conversations where id = c;
  reset role;
  res := res || ' A_delete_cascade_msgs_left=' || (select count(*) from public.messages where conversation_id = c);
  raise exception 'RLS_RESULT: %', res;
end $$;
