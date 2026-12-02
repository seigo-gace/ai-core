"""Single AI Core paid-teacher accounting owner; existing private Gate state.

No external call is authorized by this module alone. Initialization is an
owner-only initialization with evidence of the historical accounting boundary.
The existing 10 USD budget bounds new paid effects; unknown historical
cost is not zero. Existing receipts and unpaid work remain available.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import time

SCALE = 10**12
TEACHER_BUDGET_UNITS = 10 * SCALE
HASH = re.compile(r"[0-9a-f]{64}\Z")
IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,191}\Z")


class AccountingError(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise AccountingError(code)


def money(value):
    """Exact decimal input; round *up* to the accounting unit, never down."""
    require(isinstance(value,(str,Decimal,int)) and not isinstance(value,bool),
            "TEACHER_COST_INVALID")
    try:
        d=Decimal(value)
        require(d.is_finite() and 0<=d<=Decimal("1000000"),"TEACHER_COST_INVALID")
        units=int((d*SCALE).to_integral_value(rounding=ROUND_CEILING))
        return units, format(d,"f")
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise AccountingError("TEACHER_COST_INVALID") from exc


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()


def ident(v):
    return isinstance(v,str) and bool(IDENT.fullmatch(v))


def sha(v):
    return isinstance(v,str) and bool(HASH.fullmatch(v))


@dataclass(frozen=True)
class PaidAdmission:
    """Returned by the existing authenticated owner, not HTTP request JSON."""
    effect_id: str
    request_digest: str
    route_digest: str
    rights_digest: str
    model: str
    provider: str
    max_charge: str
    expires_at: int
    execution_id: str
    origin: str


@dataclass(frozen=True)
class ProviderReceipt:
    # Only the existing accounting owner may compose this from verified
    # provider and historical evidence. Never accept it from caller JSON.
    effect_id: str
    request_digest: str
    route_digest: str
    generation: str
    provider: str
    model: str
    charge: str
    evidence_digest: str
    baseline_credit: str = "0"
    migration_evidence_digest: str = ""


class TeacherLedger:
    NAME="teacher-accounting-v1.sqlite3"

    def __init__(self, state_dir):
        root=Path(state_dir)
        st=root.lstat()
        require(stat.S_ISDIR(st.st_mode) and st.st_uid==os.geteuid()
                and not st.st_mode&0o022,"TEACHER_LEDGER_DIRECTORY_INVALID")
        self.path=root/self.NAME

    @contextmanager
    def tx(self, *, create=False):
        if not create:
            try: st=self.path.lstat()
            except FileNotFoundError as exc:
                raise AccountingError("TEACHER_LEDGER_NOT_INITIALIZED") from exc
            require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid()
                    and st.st_nlink==1 and not st.st_mode&0o077,"TEACHER_LEDGER_INVALID")
        try:
            db=sqlite3.connect(self.path.resolve().as_uri()+"?mode=rw",uri=True,
                               timeout=10,isolation_level=None)
        except sqlite3.Error as exc:
            raise AccountingError("TEACHER_LEDGER_UNAVAILABLE") from exc
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except sqlite3.Error as exc:
            db.rollback()
            raise AccountingError("TEACHER_LEDGER_TRANSACTION_FAILED") from exc
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def initialize(self, *, lifetime_usage, key_limit, limit_reset,
                   migration_evidence_digest, prior_unsettled):
        # The authenticated existing owner supplies the historical boundary
        # evidence. Unknown historical cost remains unknown; only new paid
        # effects require a known budget balance.
        # The stored numeric zero is only an internal credit baseline;
        # UNKNOWN is exposed as None, not a claimed zero historical spend.
        used,raw=(0,"UNKNOWN") if lifetime_usage is None else money(lifetime_usage)
        if key_limit is not None:money(key_limit)
        require(sha(migration_evidence_digest) and isinstance(prior_unsettled,list),
                "TEACHER_MIGRATION_NOT_VERIFIED")
        holds=[]
        for old in prior_unsettled:
            require(isinstance(old,dict) and set(old)=={"effect_id","max_charge","evidence_digest"}
                    and ident(old["effect_id"]) and sha(old["evidence_digest"]),
                    "TEACHER_MIGRATION_HOLD_INVALID")
            units,_=money(old["max_charge"])
            require(units>0,"TEACHER_MIGRATION_HOLD_INVALID")
            holds.append((old["effect_id"],units,old["evidence_digest"]))
        require(len({h[0] for h in holds})==len(holds),"TEACHER_MIGRATION_HOLD_DUPLICATE")
        try:
            fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        except FileExistsError as exc:
            raise AccountingError("TEACHER_LEDGER_ALREADY_EXISTS") from exc
        os.close(fd)
        # A crash leaves the incomplete file closed; never auto-initialize over it.
        with self.tx(create=True) as db:
            db.execute("CREATE TABLE meta(id INTEGER PRIMARY KEY CHECK(id=1), baseline INTEGER NOT NULL, baseline_decimal TEXT NOT NULL, evidence TEXT NOT NULL, closed TEXT)")
            db.execute("""CREATE TABLE effects(
                effect_id TEXT PRIMARY KEY, request_digest TEXT NOT NULL,
                route_digest TEXT NOT NULL, rights_digest TEXT NOT NULL,
                model TEXT NOT NULL, provider TEXT NOT NULL, maximum INTEGER NOT NULL CHECK(maximum>0),
                state TEXT NOT NULL CHECK(state IN ('RESERVED','DISPATCHED','UNKNOWN','SETTLED')),
                created INTEGER NOT NULL, generation TEXT UNIQUE, charge INTEGER,
                charge_decimal TEXT, receipt_digest TEXT)""")
            db.execute("""CREATE TABLE execution_bindings(
                effect_id TEXT PRIMARY KEY REFERENCES effects(effect_id),
                execution_id TEXT UNIQUE, origin TEXT NOT NULL,
                baseline_credit INTEGER NOT NULL DEFAULT 0)""")
            closed=None # Preserve historical evidence; enforce current budget at reservation.
            db.execute("INSERT INTO meta VALUES(1,?,?,?,?)",(used,raw,migration_evidence_digest,closed))
            for effect,units,evidence in holds:
                db.execute("INSERT INTO effects VALUES(?,?,?,?,?,?,?,'UNKNOWN',?,NULL,NULL,NULL,NULL)",
                    (effect,evidence,evidence,evidence,"historical","historical",units,int(time.time())))
                db.execute("INSERT INTO execution_bindings(effect_id,origin) VALUES(?,'legacy')",(effect,))
        directory=os.open(self.path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)

    def migrate_execution_bindings(self, read_owner_mapping):
        """Atomic migration of pre-execution-ID ledger; no reset or inferred ID.
        The existing owner must reconcile every legacy row before migration.
        Callback is a local verified readback, not a provider dispatch.
        """
        require(callable(read_owner_mapping),"TEACHER_MIGRATION_OWNER_REQUIRED")
        with self.tx() as db:
            rows=db.execute("SELECT effect_id,request_digest,route_digest,model,provider,state,generation,maximum,charge FROM effects ORDER BY effect_id").fetchall()
            evidence_rows=[dict(zip(("effect_id","request_digest","route_digest","model","provider","state","generation","maximum_units","charge_units"),r)) for r in rows]
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='execution_bindings'").fetchone():
                require(db.execute("SELECT COUNT(*) FROM execution_bindings").fetchone()[0]==len(rows),
                        "TEACHER_MIGRATION_INCOMPLETE")
                return "ALREADY_MIGRATED"
            source=digest(evidence_rows)
            proof=read_owner_mapping(evidence_rows)
            require(isinstance(proof,dict) and set(proof)=={"source_digest","evidence_digest","bindings"} and
                    proof["source_digest"]==source and sha(proof["evidence_digest"]) and
                    isinstance(proof["bindings"],list) and len(proof["bindings"])==len(rows),
                    "TEACHER_MIGRATION_NOT_VERIFIED")
            by_effect={}
            execution_ids=set()
            for b in proof["bindings"]:
                require(isinstance(b,dict) and set(b)=={"effect_id","execution_id","origin"} and ident(b["effect_id"])
                        and b["effect_id"] not in by_effect,"TEACHER_MIGRATION_BINDING_INVALID")
                if b["origin"]=="legacy":
                    require(b["execution_id"] is None,"TEACHER_MIGRATION_BINDING_INVALID")
                else:
                    require(b["origin"] in ("chat","coordinator","teacher") and ident(b["execution_id"])
                            and b["execution_id"] not in execution_ids,"TEACHER_MIGRATION_BINDING_INVALID")
                    execution_ids.add(b["execution_id"])
                by_effect[b["effect_id"]]=b
            require(set(by_effect)=={r[0] for r in rows},"TEACHER_MIGRATION_INCOMPLETE")
            for r in rows:
                # Only actual historical placeholder rows may lack an execution ID.
                require((by_effect[r[0]]["origin"]=="legacy")==(r[3:5]==("historical","historical")),
                        "TEACHER_MIGRATION_BINDING_INVALID")
            db.execute("""CREATE TABLE execution_bindings(effect_id TEXT PRIMARY KEY REFERENCES effects(effect_id),
                execution_id TEXT UNIQUE, origin TEXT NOT NULL, baseline_credit INTEGER NOT NULL DEFAULT 0)""")
            for b in by_effect.values():
                db.execute("INSERT INTO execution_bindings(effect_id,execution_id,origin) VALUES(?,?,?)",
                           (b["effect_id"],b["execution_id"],b["origin"]))
            db.execute("CREATE TABLE IF NOT EXISTS accounting_migration(id INTEGER PRIMARY KEY CHECK(id=1), source_digest TEXT NOT NULL, evidence_digest TEXT NOT NULL)")
            db.execute("INSERT INTO accounting_migration VALUES(1,?,?)",(source,proof["evidence_digest"]))
            return "MIGRATED"

    def reconciliation_context(self,effect_id):
        require(ident(effect_id),"TEACHER_EFFECT_ID_REQUIRED")
        with self.tx() as db:
            row=db.execute("""SELECT e.state,e.generation,e.request_digest,e.route_digest,e.model,e.provider,b.origin,b.execution_id
                FROM effects e JOIN execution_bindings b USING(effect_id) WHERE e.effect_id=?""",(effect_id,)).fetchone()
            require(row is not None,"TEACHER_EFFECT_STATE_INVALID")
            return dict(zip(("state","generation","request_digest","route_digest","model","provider","origin","execution_id"),row))

    def next_reconcilable_effect(self,after="",*,include_legacy=False):
        """One existing unresolved effect, round-robin; no inferred IDs."""
        require(after=="" or ident(after),"TEACHER_EFFECT_ID_REQUIRED")
        with self.tx() as db:
            predicate="""e.state IN ('UNKNOWN','DISPATCHED') AND
                ((b.origin!='legacy' AND e.generation IS NOT NULL)
                 OR (b.origin='legacy' AND ?=1))"""
            query="""SELECT e.effect_id,b.origin FROM effects e JOIN execution_bindings b USING(effect_id)
                     WHERE """+predicate
            row=db.execute(query+" AND e.effect_id>? ORDER BY e.effect_id LIMIT 1",
                           (int(include_legacy),after)).fetchone()
            if row is None and after:
                row=db.execute(query+" ORDER BY e.effect_id LIMIT 1",(int(include_legacy),)).fetchone()
            return row

    def classify_retry(self,effect_id):
        # Not a global work stop. Local Source/Tool/KB tasks need no paid retry.
        c=self.reconciliation_context(effect_id)
        return {"effect_id":effect_id,"paid_retry":"DENIED_ALREADY_RECORDED",
                "reconciliation":"REQUIRED" if c["state"] in ("UNKNOWN","DISPATCHED") else "NO_REDISPATCH",
                "unpaid_source_work":"NOT_BLOCKED_BY_ACCOUNTING"}

    @staticmethod
    def totals(db):
        m=db.execute("SELECT baseline,closed,baseline_decimal FROM meta WHERE id=1").fetchone()
        require(m is not None and type(m[0]) is int and m[0]>=0
                and (m[2]!="UNKNOWN" or m[0]==0),"TEACHER_LEDGER_INVALID")
        settled,held=db.execute("""SELECT
            COALESCE(SUM(CASE WHEN state='SETTLED' THEN charge ELSE 0 END),0),
            COALESCE(SUM(CASE WHEN state!='SETTLED' THEN maximum ELSE 0 END),0)
            FROM effects""").fetchone()
        credit=db.execute("SELECT COALESCE(SUM(baseline_credit),0) FROM execution_bindings").fetchone()[0]
        require(0<=credit<=m[0] and credit<=settled,"TEACHER_BASELINE_CREDIT_INVALID")
        settled-=credit
        return {"historical_units":None if m[2]=="UNKNOWN" else m[0],"settled_units":settled,"held_units":held,
                "remaining_units":None if m[2]=="UNKNOWN" else max(0,TEACHER_BUDGET_UNITS-m[0]-settled-held), # Local budget, not provider balance.
                "closed":None if m[1]=="TEACHER_CAP_EXCEEDED" else m[1]}

    def status(self):
        with self.tx() as db:
            return self.totals(db)

    def reserve(self, admission, body, effect_id):
        require(isinstance(admission,PaidAdmission) and ident(effect_id)
                and admission.effect_id==effect_id and admission.request_digest==digest(body)
                and ident(admission.execution_id) and admission.origin in ("chat","coordinator","teacher")
                and sha(admission.route_digest) and sha(admission.rights_digest)
                and ident(admission.provider) and admission.model==body.get("model")
                and type(admission.expires_at) is int and admission.expires_at>int(time.time()),
                "TEACHER_ADMISSION_INVALID")
        maximum,_=money(admission.max_charge)
        require(maximum>0,"TEACHER_MAXIMUM_UNBOUNDED")
        with self.tx() as db:
            totals=self.totals(db)
            require(totals["closed"] is None,"TEACHER_LEDGER_CLOSED")
            require(db.execute("SELECT 1 FROM effects WHERE effect_id=?",(effect_id,)).fetchone() is None,
                    "TEACHER_EFFECT_ALREADY_RECORDED")
            require(db.execute("SELECT 1 FROM execution_bindings WHERE execution_id=?",(admission.execution_id,)).fetchone() is None,
                    "TEACHER_EXECUTION_ALREADY_RECORDED")
            require(totals["remaining_units"] is not None,"TEACHER_BUDGET_UNKNOWN")
            require(maximum<=totals["remaining_units"],"TEACHER_BUDGET_EXHAUSTED")
            db.execute("INSERT INTO effects VALUES(?,?,?,?,?,?,?,'RESERVED',?,NULL,NULL,NULL,NULL)",
                (effect_id,admission.request_digest,admission.route_digest,admission.rights_digest,
                 admission.model,admission.provider,maximum,int(time.time())))
            db.execute("INSERT INTO execution_bindings(effect_id,execution_id,origin) VALUES(?,?,?)",
                       (effect_id,admission.execution_id,admission.origin))

    def dispatch(self,effect_id,*,admission=None):
        with self.tx() as db:
            totals=self.totals(db)
            require(totals["closed"] is None,"TEACHER_LEDGER_CLOSED")
            require(totals["historical_units"] is not None,"TEACHER_BUDGET_UNKNOWN")
            require(totals["historical_units"]+totals["settled_units"]+totals["held_units"]<=TEACHER_BUDGET_UNITS,
                    "TEACHER_BUDGET_EXHAUSTED")
            if admission is not None:
                require(isinstance(admission,PaidAdmission) and admission.effect_id==effect_id and
                        admission.expires_at>int(time.time()),"TEACHER_ADMISSION_CHANGED")
                row=db.execute("""SELECT e.request_digest,e.route_digest,e.rights_digest,e.model,e.provider,e.maximum,
                    b.execution_id,b.origin FROM effects e JOIN execution_bindings b USING(effect_id) WHERE e.effect_id=?""",
                    (effect_id,)).fetchone()
                require(row==(admission.request_digest,admission.route_digest,admission.rights_digest,
                    admission.model,admission.provider,money(admission.max_charge)[0],admission.execution_id,admission.origin),
                    "TEACHER_ADMISSION_CHANGED")
            changed=db.execute("UPDATE effects SET state='DISPATCHED' WHERE effect_id=? AND state='RESERVED'",
                               (effect_id,)).rowcount
            require(changed==1,"TEACHER_EFFECT_STATE_INVALID")

    def unknown(self,effect_id,*,generation=None,receipt_digest=None):
        require(generation is None or ident(generation),"TEACHER_RECEIPT_INVALID")
        require(receipt_digest is None or sha(receipt_digest),"TEACHER_RECEIPT_INVALID")
        with self.tx() as db:
            conflict=(generation is not None and db.execute(
                "SELECT 1 FROM effects WHERE generation=? AND effect_id!=?",
                (generation,effect_id)).fetchone() is not None)
            # Duplicate upstream IDs are not evidence of a free second call.
            # Keep the reservation and receipt hash, close new dispatch.
            if conflict:
                db.execute("UPDATE meta SET closed='TEACHER_GENERATION_CONFLICT' WHERE id=1")
                generation=None
            changed=db.execute("UPDATE effects SET state='UNKNOWN',generation=?,receipt_digest=? WHERE effect_id=? AND state='DISPATCHED'",
                               (generation,receipt_digest,effect_id)).rowcount
            require(changed==1,"TEACHER_EFFECT_STATE_INVALID")

    def receipt_status(self,effect_id):
        # Owner-side readback for reconciliation; no prompts, keys or content.
        require(ident(effect_id),"TEACHER_EFFECT_ID_REQUIRED")
        with self.tx() as db:
            row=db.execute("SELECT state,generation,maximum,charge,receipt_digest FROM effects WHERE effect_id=?",
                           (effect_id,)).fetchone()
            require(row is not None,"TEACHER_EFFECT_STATE_INVALID")
            return dict(zip(("state","generation","maximum_units","charge_units","receipt_digest"),row))

    def receipt_readback(self,effect_id):
        """Expose only existing owner accounting evidence; never dispatch."""
        require(ident(effect_id),"TEACHER_EFFECT_ID_REQUIRED")
        with self.tx() as db:
            row=db.execute("""SELECT e.state,e.generation,e.maximum,e.charge,e.receipt_digest,
                b.execution_id,b.origin FROM effects e JOIN execution_bindings b USING(effect_id)
                WHERE e.effect_id=?""",(effect_id,)).fetchone()
            require(row is not None,"TEACHER_EFFECT_STATE_INVALID")
            receipt={"schema":"gace.ai-core.teacher-receipt/v1","effect_id":effect_id,
                    **dict(zip(("state","generation","maximum_units","charge_units","receipt_digest","execution_id","origin"),row))}
            # Direct SFT needs an independent binding to the exact answer, not
            # merely a charge receipt. Historical receipt bytes stay unchanged.
            if (effect_id.startswith("case-teacher-direct-") and row[0]=="SETTLED"
                    and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='teacher_completions'").fetchone() is not None):
                saved=db.execute("""SELECT e.request_digest,c.generation,c.receipt_digest,c.output_digest,c.output
                    FROM effects e JOIN teacher_completions c USING(effect_id)
                    WHERE e.effect_id=?""",(effect_id,)).fetchone()
                if saved is not None:
                    require(saved[1:3]==(row[1],row[4]) and sha(saved[0]),
                            "TEACHER_COMPLETION_BINDING_INVALID")
                    # Corrupt storage or completion bindings are not semantic
                    # answer failures; the case loop must never suppress them.
                    try:
                        value=json.loads(saved[4])
                        require(digest(value)==saved[3],"TEACHER_COMPLETION_BINDING_INVALID")
                        choices=value["choices"]
                        require(len(choices)==1 and choices[0]["finish_reason"]=="stop",
                                "TEACHER_COMPLETION_BINDING_INVALID")
                        content=choices[0]["message"]["content"]
                        require(isinstance(content,str),"TEACHER_COMPLETION_BINDING_INVALID")
                    except (ValueError,TypeError,KeyError,IndexError) as exc:
                        raise AccountingError("TEACHER_COMPLETION_BINDING_INVALID") from exc
                    try:
                        answer=json.loads(content)
                        require(isinstance(answer,dict) and set(answer)=={"answer"} and
                                isinstance(answer["answer"],str) and bool(answer["answer"].strip()),
                                "TEACHER_DIRECT_ANSWER_INVALID")
                    except (ValueError,TypeError,KeyError,IndexError) as exc:
                        raise AccountingError("TEACHER_DIRECT_ANSWER_INVALID") from exc
                    receipt["request_digest"]=saved[0]
                    receipt["answer_digest"]=digest(answer["answer"])
            return receipt

    def read_completion(self,effect_id,body):
        """Recover only the exact settled synthetic request, never dispatch.
        The output was atomically retained with its original settled charge.
        Historical or incomplete results are not reconstructed from metadata.
        """
        require(ident(effect_id),"TEACHER_EFFECT_ID_REQUIRED")
        with self.tx() as db:
            row=db.execute("SELECT state,request_digest,generation,maximum,charge,receipt_digest FROM effects WHERE effect_id=?",(effect_id,)).fetchone()
            require(row is not None and row[1]==digest(body),"TEACHER_COMPLETION_REQUEST_MISMATCH")
            require(row[0]=="SETTLED" and ident(row[2]) and type(row[4]) is int and row[4]<=row[3]
                    and sha(row[5]),"TEACHER_COMPLETION_NOT_SETTLED")
            require(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='teacher_completions'").fetchone() is not None,
                    "TEACHER_COMPLETION_NOT_RECORDED")
            saved=db.execute("SELECT generation,receipt_digest,output_digest,output FROM teacher_completions WHERE effect_id=?",(effect_id,)).fetchone()
            require(saved is not None,"TEACHER_COMPLETION_NOT_RECORDED")
            require(saved[:2]==(row[2],row[5]),"TEACHER_COMPLETION_BINDING_INVALID")
            try:
                value=json.loads(saved[3])
                require(isinstance(value,dict) and digest(value)==saved[2],"TEACHER_COMPLETION_BINDING_INVALID")
            except (ValueError,TypeError) as exc:
                raise AccountingError("TEACHER_COMPLETION_BINDING_INVALID") from exc
            return value

    def reconcile(self,effect_id,read_provider_receipt):
        """Read-only provider lookup through the authorized owner, never resend.
        A missing/late receipt leaves the hold intact, including after SIGKILL.
        Legacy credit requires exact migration evidence and avoids double count.
        """
        require(ident(effect_id) and callable(read_provider_receipt),"TEACHER_RECONCILE_OWNER_REQUIRED")
        with self.tx() as db:
            row=db.execute("""SELECT e.state,e.request_digest,e.route_digest,e.generation,
                e.provider,e.model,e.maximum,b.origin,m.evidence
                FROM effects e JOIN execution_bindings b USING(effect_id) CROSS JOIN meta m
                WHERE e.effect_id=? AND m.id=1""",(effect_id,)).fetchone()
            require(row is not None and row[0] in ("DISPATCHED","UNKNOWN","SETTLED"),
                    "TEACHER_RECONCILE_STATE_INVALID")
        receipt=read_provider_receipt(effect_id,row[3])
        require(isinstance(receipt,ProviderReceipt),"TEACHER_RECONCILE_PENDING")
        require(receipt.effect_id==effect_id and receipt.request_digest==row[1]
                and receipt.route_digest==row[2] and ident(receipt.generation)
                and (row[3] is None or receipt.generation==row[3])
                and ident(receipt.provider) and isinstance(receipt.model,str)
                and bool(receipt.model) and sha(receipt.evidence_digest),"TEACHER_RECONCILE_BINDING_INVALID")
        charge,raw=money(receipt.charge)
        credit,_=money(receipt.baseline_credit)
        if row[7]!="legacy":
            require(credit==0 and receipt.migration_evidence_digest=="",
                    "TEACHER_RECONCILE_CREDIT_DENIED")
            return self.settle(effect_id,generation=receipt.generation,charge=receipt.charge,
                 provider=receipt.provider,model=receipt.model,receipt_digest=receipt.evidence_digest)
        require(receipt.migration_evidence_digest==row[8] and credit<=charge,
                "TEACHER_RECONCILE_LEGACY_EVIDENCE_INVALID")
        violation=None
        with self.tx() as db:
            current=db.execute("SELECT state,generation,charge_decimal,receipt_digest,provider,model FROM effects WHERE effect_id=?",(effect_id,)).fetchone()
            if current[0]=="SETTLED":
                old=db.execute("SELECT baseline_credit FROM execution_bindings WHERE effect_id=?",(effect_id,)).fetchone()[0]
                require(current[1:]==(receipt.generation,raw,receipt.evidence_digest,receipt.provider,receipt.model) and old==credit,
                        "TEACHER_SETTLEMENT_CONFLICT")
                return
            require(current[0]=="UNKNOWN" and current[1] in (None,receipt.generation),
                    "TEACHER_RECONCILE_STATE_INVALID")
            require(db.execute("SELECT 1 FROM effects WHERE generation=? AND effect_id!=?",
                    (receipt.generation,effect_id)).fetchone() is None,"TEACHER_GENERATION_ALREADY_RECORDED")
            credited=db.execute("SELECT COALESCE(SUM(baseline_credit),0) FROM execution_bindings").fetchone()[0]
            baseline=db.execute("SELECT baseline FROM meta WHERE id=1").fetchone()[0]
            require(credited+credit<=baseline,"TEACHER_BASELINE_CREDIT_INVALID")
            db.execute("UPDATE effects SET state='SETTLED',generation=?,charge=?,charge_decimal=?,receipt_digest=?,provider=?,model=? WHERE effect_id=?",
                    (receipt.generation,charge,raw,receipt.evidence_digest,receipt.provider,receipt.model,effect_id))
            db.execute("UPDATE execution_bindings SET baseline_credit=? WHERE effect_id=?",(credit,effect_id))
            if charge>row[6]:
                violation="TEACHER_RESERVATION_EXCEEDED"
                db.execute("UPDATE meta SET closed=? WHERE id=1",(violation,))
        if violation: raise AccountingError(violation)

    def settle(self,effect_id,*,generation,charge,provider,model,receipt_digest,completion=None):
        require(ident(generation) and sha(receipt_digest),"TEACHER_RECEIPT_INVALID")
        units,raw=money(charge)
        with self.tx() as db:
            row=db.execute("SELECT state,maximum,provider,model,generation,charge_decimal,receipt_digest FROM effects WHERE effect_id=?",
                           (effect_id,)).fetchone()
            require(row is not None,"TEACHER_EFFECT_STATE_INVALID")
            origin=db.execute("SELECT origin FROM execution_bindings WHERE effect_id=?",(effect_id,)).fetchone()
            require(origin is not None and origin[0]!="legacy","TEACHER_RECONCILE_LEGACY_EVIDENCE_REQUIRED")
            if row[0]=="SETTLED":
                require((generation,raw,receipt_digest)==row[4:] and
                        (provider,model)==row[2:4],"TEACHER_SETTLEMENT_CONFLICT")
                return
            require(row[0] in ("DISPATCHED","UNKNOWN"),"TEACHER_EFFECT_STATE_INVALID")
            # Correlation and real charge are retained even on provider drift
            # or ceiling violation. Such a result is not an accepted completion.
            require(row[4]==generation or (row[0]=="DISPATCHED" and row[4] is None),
                    "TEACHER_GENERATION_BINDING_MISMATCH")
            dup=db.execute("SELECT effect_id FROM effects WHERE generation=? AND effect_id!=?",(generation,effect_id)).fetchone()
            require(dup is None,"TEACHER_GENERATION_ALREADY_RECORDED")
            violation=("TEACHER_ROUTE_CHANGED" if (provider,model)!=row[2:4] else
                       "TEACHER_RESERVATION_EXCEEDED" if units>row[1] else None)
            db.execute("UPDATE effects SET state='SETTLED',generation=?,charge=?,charge_decimal=?,receipt_digest=? WHERE effect_id=?",
                       (generation,units,raw,receipt_digest,effect_id))
            if violation:
                db.execute("UPDATE meta SET closed=? WHERE id=1",(violation,))
            elif completion is not None:
                # Same private accounting transaction: no second ledger and
                # no window where a returned lesson is lost after settlement.
                # Only the Gate's normalized, complete response is retained.
                db.execute("""CREATE TABLE IF NOT EXISTS teacher_completions(
                    effect_id TEXT PRIMARY KEY REFERENCES effects(effect_id),
                    generation TEXT NOT NULL, receipt_digest TEXT NOT NULL,
                    output_digest TEXT NOT NULL, output TEXT NOT NULL)""")
                db.execute("INSERT INTO teacher_completions VALUES(?,?,?,?,?)",
                    (effect_id,generation,receipt_digest,digest(completion),
                     json.dumps(completion,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)))
        if violation:
            raise AccountingError(violation)


class TeacherPaidOwner:
    """The existing owner supplies a trusted packet/route/rights readback.

    Client fields cannot grant admission. Production construction is not
    performed until that readback and the existing ledger are connected.
    """
    def __init__(self,ledger,authorize,read_coverage=None,*,read_legacy_receipt=None,read_case_disclosure=None):
        require(isinstance(ledger,TeacherLedger) and callable(authorize),
                "TEACHER_PAID_OWNER_NOT_CONNECTED")
        self.ledger,self.authorize=ledger,authorize
        require(read_coverage is None or callable(read_coverage),"TEACHER_COVERAGE_OWNER_INVALID")
        self.read_coverage=read_coverage
        require(read_legacy_receipt is None or callable(read_legacy_receipt),"TEACHER_RECONCILE_OWNER_REQUIRED")
        self.read_legacy_receipt=read_legacy_receipt
        require(read_case_disclosure is None or callable(read_case_disclosure),"TEACHER_CASE_DISCLOSURE_OWNER_INVALID")
        self.read_case_disclosure=read_case_disclosure

    def execute(self,effect_id,body,transport,*,project_completion=None,case_packet=None):
        require(ident(effect_id),"TEACHER_EFFECT_ID_REQUIRED")
        require(effect_id.startswith("case-teacher-")== (case_packet is not None),
                "TEACHER_CASE_PACKET_REQUIRED")
        if case_packet is not None:
            require(callable(self.read_case_disclosure),"TEACHER_CASE_DISCLOSURE_OWNER_NOT_CONNECTED")
            require(isinstance(case_packet,dict) and case_packet.get("effect_id")==effect_id
                    and case_packet.get("request_digest")==digest(body),
                    "TEACHER_CASE_PACKET_MISMATCH")
            if case_packet.get("schema")=="gace.ai-core.case-teacher-request/v2":
                lineage=case_packet.get("recoach")
                require(isinstance(lineage,dict) and ident(lineage.get("parent_effect_id"))
                        and lineage["parent_effect_id"]!=effect_id and sha(lineage.get("parent_receipt_digest")),
                        "TEACHER_CASE_RECOACH_PARENT_INVALID")
                prior=self.ledger.receipt_readback(lineage["parent_effect_id"])
                require(prior["state"]=="SETTLED" and digest(prior)==lineage["parent_receipt_digest"],
                        "TEACHER_CASE_RECOACH_PARENT_INVALID")
        def read_admission():
            admission=self.authorize(effect_id,body)
            proof=None
            if case_packet is not None:
                # A client cannot relabel a LOCAL_ONLY baseline. The existing
                # pinned paid owner must independently authorize the complete
                # case (source, answer and exact normalized request).
                proof=self.read_case_disclosure(case_packet)
                require(isinstance(proof,dict) and set(proof)=={
                    "schema","effect_id","packet_digest","request_digest","data_class",
                    "rights_digest","expires_at"}
                    and proof["schema"]=="gace.ai-core.teacher-case-disclosure/v1"
                    and proof["effect_id"]==effect_id
                    and proof["packet_digest"]==digest(case_packet)
                    and proof["request_digest"]==digest(body)
                    and proof["data_class"] in ("SYNTHETIC_QUALIFICATION","AUTHORIZED_KB")
                    and isinstance(admission,PaidAdmission)
                    and proof["rights_digest"]==admission.rights_digest
                    and sha(proof["rights_digest"])
                    and type(proof["expires_at"]) is int
                    and type(admission.expires_at) is int
                    and proof["expires_at"]>=admission.expires_at>int(time.time()),
                    "TEACHER_CASE_DISCLOSURE_DENIED")
            return admission,proof
        admission,proof=read_admission()
        self.ledger.reserve(admission,body,effect_id)
        # Re-read both owner decisions immediately before the external effect.
        # Changed scope/price/right retains the hold and sends no request.
        current,current_proof=read_admission()
        require(current==admission and current_proof==proof and admission.expires_at>int(time.time()),
                "TEACHER_ADMISSION_CHANGED")
        self.ledger.dispatch(effect_id,admission=admission)
        try:
            value=transport()
        except BaseException:
            self.ledger.unknown(effect_id)
            raise
        # Save accounting before semantic/finish/model response validation.
        # Missing receipt/cost or a lost response retains the entire maximum.
        generation=None
        partial_proof=None
        try:
            require(isinstance(value,dict),"TEACHER_RECEIPT_INVALID")
            candidate=value.get("id")
            if ident(candidate):
                generation=candidate
                partial_proof=digest({"generation":generation,
                    "provider":value.get("provider") if isinstance(value.get("provider"),str) else None,
                    "model":value.get("model") if isinstance(value.get("model"),str) else None})
            provider,model=(value.get(k) for k in ("provider","model"))
            usage=value.get("usage")
            require(isinstance(usage,dict) and ident(generation) and ident(provider)
                    and isinstance(model,str),"TEACHER_RECEIPT_INVALID")
            charge=usage.get("cost")
            _,raw=money(charge)
            proof=digest({"generation":generation,"provider":provider,"model":model,"charge":raw})
        except (AccountingError,TypeError,ValueError):
            self.ledger.unknown(effect_id,generation=generation,receipt_digest=partial_proof)
            raise AccountingError("TEACHER_RECEIPT_UNKNOWN") from None
        # A bad/incomplete output is still billed. Do not persist raw provider
        # responses or reasoning, and do not infer an answer from accounting.
        completion=None
        projection_failed=False
        if project_completion is not None:
            try:
                require(callable(project_completion),"TEACHER_COMPLETION_PROJECTOR_INVALID")
                completion=project_completion(value)
                if completion is not None:
                    require(isinstance(completion,dict),"TEACHER_COMPLETION_PROJECTION_INVALID")
                    # Detect a non-serializable projection before entering the
                    # atomic settlement transaction, which must retain the
                    # actual charge even if no usable answer can be retained.
                    json.dumps(completion,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
            except Exception:
                completion=None
                projection_failed=True
        try:
            self.ledger.settle(effect_id,generation=generation,charge=charge,
                provider=provider,model=model,receipt_digest=proof,completion=completion)
        except AccountingError as exc:
            if str(exc) not in ("TEACHER_ROUTE_CHANGED","TEACHER_RESERVATION_EXCEEDED"):
                self.ledger.unknown(effect_id,generation=generation,receipt_digest=proof)
            raise
        if projection_failed:
            raise AccountingError("TEACHER_COMPLETION_PROJECTION_FAILED")
        return value


def validate_teacher_coverage(need_digest,result):
    require(sha(need_digest),"TEACHER_COVERAGE_NEED_INVALID")
    fields={"schema","need_digest","decision","topic","asset_refs","evidence_sha256","owner_id","expires_at"}
    require(isinstance(result,dict) and set(result)==fields and result["schema"]=="gace.kb.auto-coverage/v1"
            and result["need_digest"]==need_digest and result["decision"] in ("COVERED","TEACHER_REQUIRED")
            and result["topic"] in ("requirements","architecture","orchestration","debugging","recovery","quality","kb","javascript")
            and ident(result["owner_id"]) and sha(result["evidence_sha256"])
            and type(result["expires_at"]) is int and result["expires_at"]>int(time.time())
            and isinstance(result["asset_refs"],list) and len(result["asset_refs"])<=128
            and all(ident(x) for x in result["asset_refs"])
            and len(set(result["asset_refs"]))==len(result["asset_refs"])
            and (result["decision"]!="COVERED" or bool(result["asset_refs"])),"TEACHER_COVERAGE_RECEIPT_INVALID")
    return result


def connect_teacher_paid_owner(state_dir,authority_sha256,*,training_authority_sha256=None):
    """Compose the existing paid Gate with an actual, pre-provisioned owner.

    No automatic ledger creation, balance reset, inferred rights, new credential
    or provider request. The fixed private module must read current owner
    authorization on every call; its result is not HTTP caller JSON.
    """
    # A separately configured teacher authority remains supported. When none
    # is configured, the existing pinned Core training authority may own
    # both responsibilities. Neither a missing callback nor an invalid pin
    # is permission, and an explicitly configured teacher pin never falls back.
    shared=authority_sha256 in (None,"")
    if shared:
        authority_sha256=training_authority_sha256
    if authority_sha256 in (None,""):
        return None
    require(sha(authority_sha256),"TEACHER_AUTHORITY_HASH_REQUIRED")
    if __package__:
        from .training_owner_worker import authority_source,load_pinned_authority_module
        from .model_gate import AdmissionError
    else:
        from training_owner_worker import authority_source,load_pinned_authority_module
        from model_gate import AdmissionError
    ledger=TeacherLedger(state_dir)
    ledger.status() # actual effect ledger; historical total may be unknown
    path=Path(state_dir)/("training-owner" if shared else "teacher-owner")/"authority.py"
    module=load_pinned_authority_module(path,authority_sha256)
    reader=getattr(module,"authorize_paid_teacher",None)
    require(callable(reader),"TEACHER_PAID_OWNER_NOT_CONNECTED")
    fields={"effect_id","request_digest","route_digest","rights_digest","model",
            "provider","max_charge","expires_at","execution_id","origin"}
    def authorize(effect_id,body):
        try:
            authority_source(path,authority_sha256)
            result=reader(effect_id,body)
            authority_source(path,authority_sha256)
        except AdmissionError as exc:
            raise AccountingError("TEACHER_AUTHORITY_CHANGED") from exc
        # Cross-module owner adapters may return an exact mapping; all fields
        # still undergo the existing reserve/dispatch and equality checks.
        if isinstance(result,dict):
            require(set(result)==fields,"TEACHER_ADMISSION_INVALID")
            result=PaidAdmission(**result)
        require(isinstance(result,PaidAdmission),"TEACHER_ADMISSION_INVALID")
        return result
    coverage_reader=getattr(module,"read_auto_coverage",None)
    def read_coverage(need_digest):
        require(sha(need_digest) and callable(coverage_reader),"TEACHER_COVERAGE_OWNER_NOT_CONNECTED")
        try:
            authority_source(path,authority_sha256)
            result=coverage_reader(need_digest)
            authority_source(path,authority_sha256)
        except AdmissionError as exc:
            raise AccountingError("TEACHER_AUTHORITY_CHANGED") from exc
        return validate_teacher_coverage(need_digest,result)
    legacy_reader=getattr(module,"read_legacy_provider_receipt",None)
    def read_legacy_receipt(effect_id,generation):
        # The existing accounting authority alone may correlate historical
        # effects, actual provider evidence and migration credit.
        try:
            authority_source(path,authority_sha256)
            value=legacy_reader(effect_id,generation)
            authority_source(path,authority_sha256)
        except AdmissionError as exc:
            raise AccountingError("TEACHER_AUTHORITY_CHANGED") from exc
        if value is None:return None
        if isinstance(value,dict):
            require(set(value)==set(ProviderReceipt.__dataclass_fields__),"TEACHER_RECONCILE_BINDING_INVALID")
            value=ProviderReceipt(**value)
        require(isinstance(value,ProviderReceipt),"TEACHER_RECONCILE_BINDING_INVALID")
        return value
    case_reader=getattr(module,"read_case_disclosure",None)
    def read_case_disclosure(packet):
        try:
            authority_source(path,authority_sha256)
            result=case_reader(packet)
            authority_source(path,authority_sha256)
        except AdmissionError as exc:
            raise AccountingError("TEACHER_AUTHORITY_CHANGED") from exc
        except (OSError,ValueError,TypeError,KeyError):
            raise AccountingError("TEACHER_CASE_DISCLOSURE_DENIED") from None
        return result
    return TeacherPaidOwner(ledger,authorize,read_coverage=read_coverage if callable(coverage_reader) else None,
                            read_legacy_receipt=read_legacy_receipt if callable(legacy_reader) else None,
                            read_case_disclosure=read_case_disclosure if callable(case_reader) else None)
